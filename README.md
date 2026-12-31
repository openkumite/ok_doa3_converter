# ok_doa3_converter

Converts your own *Dead or Alive 3* disc (Xbox, USA) into standard files: fighters with their motions, stages with their
animations and effects, pictures, music, voices, sounds and movies, with an HTML5 gallery to look through them. It is one
of the converters of [OpenKumite](https://github.com/openkumite/openkumite), an open-source 3D fighting game engine, and
reads discs through [ok_converter_common](https://github.com/openkumite/ok_converter_common).

> **Unofficial.** ok_doa3_converter is not affiliated with, endorsed or sponsored by Koei Tecmo. Dead or Alive is a
> trademark of Koei Tecmo. This repository contains no game data: you need your own legally obtained disc, which the
> converter reads on your computer. Do not ask for, or share, disc images or converted files.

To play it in OpenKumite, use [ok_doa3_pak_builder](https://github.com/openkumite/ok_doa3_pak_builder), which takes this
converter's pack (`src/pack.rs`).

## Usage

    cargo build --release
    target/release/doa3conv convert "game.iso" -o out     # or a .zip or .7z with one
    target/release/doa3conv serve out                     # then open http://127.0.0.1:8080/
    target/release/doa3conv pack "game.iso" -o pack       # what OpenKumite's pak is made of; --skip music,movies
    target/release/doa3conv ls "game.iso"                 # the disc's files with their original names

`-p image,model,stage,audio,video` converts some kinds and keeps the rest. Sound and movies need `ffmpeg`. The gallery
loads three.js from the network. An archive is unpacked into a temporary file of about 7 GB first.

| Folder | What |
|---|---|
| `models/char/ID.glb` | A costume: skeleton and skin; a fighter's first costume also holds the motions |
| `models/stage/ID.glb` | A stage with its moving parts, lights and effects |
| `images/` | PNG, in the disc's own folders |
| `audio/` | Ogg Opus: music, voices, and the sound banks |
| `video/` | MP4 (H.264) |
| `manifest.json` | All of it, with names, lengths and sizes |

## How it reads the disc

| File | What |
|---|---|
| `src/disc.rs` | The Xbox file system, AFS archives, and the executable, which holds the files' names |
| `src/xpr.rs` | Models and textures (XPR0) |
| `src/character.rs`, `src/motion.rs` | Skeletons, skins and motions |
| `src/stage.rs`, `src/x86.rs` | Stages: the game's own code places and moves their parts, so an x86 interpreter runs it from your disc |
| `src/fight.rs` | Commands, attacks, throws, holds and what follows a hit |
| `src/export.rs`, `src/convert.rs` | The gallery's files |
| `src/pack.rs` | The pack for OpenKumite; its layout is described at the top |

Without the feature `cli` (on by default) the library has no threads, ffmpeg or command line: the pak builder uses it so.

## Not converted

- The swing of hair and clothes as motions: the game computes it (the gallery does too).
- Lens flares, and one steam effect of the laboratory.
- The gallery's Lost World (Lower) and Lorelei (Indoor) show the stage above them: the game moves its world when somebody
  falls there. The pack has these places on their own.
- Discs of other regions are refused or untested.

## Checks

`sh check.sh` runs formatting, clippy, the tests and `cargo deny`; the git hooks (cargo-husky) and CI run it.

## License

MIT ([LICENSE](LICENSE)).
