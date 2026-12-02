# Spectra X

The Megarepo for Randomness: Unknown, and Spectra X

## About

A terrain viewer for Casuaitles: Unknown. Game and Assets by Orsoniks. Redrawn entity assets provided by Jimmyking.

> This used to be a project meant for seedcracking CU's terrain generation, as well RNG manipulation tools for the game. Since then, it has been understood that terrain generation cannot be computationally reversed.
>
> ... Perhaps some day, I'll work out RNG manipulation, to go in a separate repository.

## Contents:

- (LEGACY_STATIC_ANALYZER deleted since c661106) Spectra 1
    - First iteration of generating CU terrain outside of the game, abandoned due to lack of maintainability in favour of Spectra 2
- Spectra 2
    - Sandbox of tools and unity shims dedicated to Unity/C# to Python transpilation. Contains a tkinter terrain generator, but it isn't complete.
- Spectra 3
    - Pyodide website making use of Spectra 2's tools to implement a best-effort terrain generator for CU
- spectra3-packager
    - a tool to package CU terrain generation code and structure prefabs into files for Spectra3

## Extras:

Writeup of the project can be found in [writeup.md](writeup.md).

Project is licensed under the MIT License. See [LICENSE](LICENSE) for more information.

Made by Kaemori, with contributions from Jimmyking, Orsoniks, and others.
