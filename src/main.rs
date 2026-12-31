use anyhow::Result;
use clap::{Parser, Subcommand};
use ok_converter_common::disc::Disc;
use ok_converter_common::io::{self, Ctx, DiscFile, StdDisc, StdFs};
use ok_doa3_converter::{convert::Game, export, pack, serve, xpr};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "doa3conv", about = "Converts Dead or Alive 3 (Xbox, USA) into modern formats")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// List the disc's files with their original names; every model file is parsed
    Ls { disc: PathBuf },
    /// Convert the disc image (needs ffmpeg for sound and movies)
    Convert {
        disc: PathBuf,
        #[arg(short, long, default_value = "out")]
        out: PathBuf,
        #[arg(short, long, value_delimiter = ',', default_values_t = export::PHASES.map(String::from))]
        phases: Vec<String>,
    },
    /// Write the pack for OpenKumite (needs no ffmpeg)
    Pack {
        disc: PathBuf,
        #[arg(short, long, default_value = "pack")]
        out: PathBuf,
        /// Parts to leave out: music, movies
        #[arg(long, value_delimiter = ',')]
        skip: Vec<String>,
    },
    /// Serve the gallery on this computer
    Serve {
        #[arg(default_value = "out")]
        out: PathBuf,
        #[arg(short, long, default_value_t = 8080)]
        port: u16,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Convert { disc, out, phases } => export::run(&Game::open(&*open(&disc, &out)?)?, &out, &phases)?,
        Cmd::Pack { disc, out, skip } => {
            let src = open(&disc, &out)?;
            let skip: Vec<&str> = skip.iter().map(String::as_str).collect();
            pack::convert(&Ctx { out: &StdFs(out), log: &io::print_line, jobs: io::jobs_from(&[]) }, &*src, &skip)?
        }
        Cmd::Serve { out, port } => serve::serve(&out, port)?,
        Cmd::Ls { disc } => {
            let g = Game::open(&*open(&disc, &std::env::temp_dir())?)?;
            for e in &g.files {
                let mut note = String::new();
                if e.path.ends_with(".xpr") {
                    note = match xpr::parse(&g.disc.entry(e)?) {
                        Ok(x) => format!("{} textures, {} objects", x.textures.len(), x.objects.len()),
                        Err(e) => format!("ERROR {e:#}"),
                    };
                }
                println!("{:>9} {} {note}", e.size, e.path);
            }
        }
    }
    Ok(())
}

/// The image at `path` in any format the common reader knows, an archive unpacked into a temporary file in `scratch`.
/// It needs an ISO 9660 part, which an image of the game partition alone lacks: that is read as it is.
fn open(path: &Path, scratch: &Path) -> Result<Box<dyn DiscFile>> {
    std::fs::create_dir_all(scratch)?;
    match Disc::open_path_in(path, scratch, &io::print_line) {
        Ok(d) => Ok(Box::new(d.data()?.clone())),
        Err(e) => {
            let plain = StdDisc(path.to_owned());
            if ok_doa3_converter::disc::Disc::open(&plain).is_ok() { Ok(Box::new(plain)) } else { Err(e) }
        }
    }
}
