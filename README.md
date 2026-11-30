<div align="center">

# Dither Guy
<img src="https://github.com/user-attachments/assets/d6c1b190-34ef-4408-9de6-c237e8e3dde5" width="180" alt="dither guy logo" />

**Dither Guy** is a software inspired by [Dither Boy](https://studioaaa.com/product/dither-boy/)

[![Build Status](https://img.shields.io/github/actions/workflow/status/manoelpiovesan/dither-guy/main.yml?style=for-the-badge)](https://github.com/manoelpiovesan/dither-guy/actions)
[![Latest Release](https://img.shields.io/github/v/release/manoelpiovesan/dither-guy?style=for-the-badge)](https://github.com/manoelpiovesan/dither-guy/releases/latest)
[![Downloads](https://img.shields.io/github/downloads/manoelpiovesan/dither-guy/total?style=for-the-badge)](https://github.com/manoelpiovesan/dither-guy/releases)
[![GitHub downloads (latest release)](https://img.shields.io/github/downloads/manoelpiovesan/dither-guy/latest/total?style=for-the-badge)](https://github.com/manoelpiovesan/dither-guy/releases/latest)
[![License](https://img.shields.io/github/license/manoelpiovesan/dither-guy?style=for-the-badge)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-black?style=for-the-badge)](https://github.com/manoelpiovesan/dither-guy/releases)
[![Ko-Fi](https://img.shields.io/badge/Support-Ko--Fi-ff5f5f?style=for-the-badge&logo=kofi&logoColor=white)](https://ko-fi.com/L3L61SRB88)

<br>

[Download](https://github.com/manoelpiovesan/dither-guy/releases/latest) •
[Development](#development) •
[Contributors](#contributors)

</div>

## About

**Dither Guy** is a software inspired by [Dither Boy](https://studioaaa.com/product/dither-boy/), designed to create graphic dithering effects similar to those found on old displays and low color-depth systems.

The project focuses on providing a simple and straightforward tool for applying dithering to images and videos, preserving a controlled and retro visual aesthetic.

## ASCII Art mode

Besides the classic dithering algorithms, Dither Guy includes a real ASCII-art renderer that replaces each cell with a character (` `, `.`, `:`, `+`, `*`, `#`, `%`, `@`, …) chosen by its luminance. It works for images, video preview and video export.

Select one of the **ASCII Art** entries in the *Algorithm* dropdown:

* **ASCII Standard** — classic 10-character ramp
* **ASCII Dense** — ~70-character ramp for finer tonal detail
* **ASCII Minimal** — short 6-character ramp
* **ASCII Blocks** — Unicode shade blocks (`░ ▒ ▓ █`)
* **ASCII Full-Color** — standard ramp tinted with the original cell colours

Controls behave as usual: **Pixel Size** sets the character cell size, **Threshold** biases the luminance mapping, the **Colour** picker tints the glyphs when the *B&W* palette is active, and any other **Palette** tints each glyph with the palette colour closest in hue (near-black entries are skipped).

# Preview


<p align="center">
  <img src="ui_screenshot.png" alt="Dither Guy Screenshot" width="100%">
</p>


<p align="center">
  <img src="ui_video.gif" alt="Dither Guy Video Demo" width="200%">
</p>


# Installation

Download the latest release for your platform:

###  [Windows](https://github.com/manoelpiovesan/dither-guy/releases/latest) | [Linux](https://github.com/manoelpiovesan/dither-guy/releases/latest) | [macOS](https://github.com/manoelpiovesan/dither-guy/releases/latest)

# Development

```bash
python3 -m venv venv

source venv/bin/activate

pip install -r requirements.txt

python3 main.py
````

# Star this repository
If you find this project useful or interesting, please consider giving it a star on GitHub.

# Contributors

Special thanks to everyone contributing and supporting the project.

* [@shahil-sk](https://github.com/shahil-sk)
* [@momed081](https://github.com/momed081)
* Timo Frank (supporter)


# Support the Project

If you enjoy the project and want to support future development:

<p align="left">
  <a href="https://ko-fi.com/L3L61SRB88">
    <img src="https://ko-fi.com/img/githubbutton_sm.svg" alt="Ko-Fi">
  </a>
</p>
  </a>
</p>

<div align="center">
