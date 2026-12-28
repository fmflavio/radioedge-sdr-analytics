# RTL-SDR Native Driver Setup (`librtlsdr`)

To keep the repository clean, cross-platform, and free of precompiled executables, native `librtlsdr` binaries are installed via your operating system package manager or placed locally in this folder on Windows.

## Linux (Ubuntu / Debian)
```bash
sudo apt update && sudo apt install -y librtlsdr-dev rtl-sdr ffmpeg portaudio19-dev
```

## macOS (Homebrew)
```bash
brew install librtlsdr ffmpeg portaudio
```

## Windows
1. Plug in the **RTL-SDR V4** USB receiver and install the generic **WinUSB** driver using [Zadig](https://zadig.akeo.ie/).
2. Download the official 64-bit `rtlsdr.dll` release from [RTL-SDR Blog / Osmocom Releases](https://github.com/rtlsdrblog/rtl-sdr-blog/releases) and place `rtlsdr.dll` (and `pthreadVC2.dll` / `libusb-1.0.dll`) inside this directory (`tools/rtl-sdr/`). `main.py` automatically prepends `tools/rtl-sdr/` to `PATH` at startup.
3. Ensure `ffmpeg` is installed (`winget install Gyan.FFmpeg`).
