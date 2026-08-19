# Desktop Fly (Linux)

Linux port of **[DenisSergeevitch/desktop-fly](https://github.com/DenisSergeevitch/desktop-fly)**
by Denis Shiryaev. Always credit the original:

**https://github.com/DenisSergeevitch/desktop-fly**

The Mac app is a 3D fruit fly on a transparent desktop overlay, driven by a live
leaky-integrate-and-fire simulation of a 668-neuron FlyWire v783 circuit. This
repository is a Python rewrite of that idea for **one specific Linux machine**,
not a general multi-distro product.

![Demo: cursor loom, escape, brain click](assets/demo.gif)

## This machine

Tuned and tested on:

- **CPU:** AMD Ryzen 5 5500U with Radeon Graphics (12 threads)
- **GPU:** AMD Radeon (Renoir/Cezanne), `amdgpu`
- **OS:** Ubuntu 24.04 LTS, GNOME Shell 46, **Wayland**
- **Display:** ~2560×1440 (X11 root can be taller if a second monitor is attached)
- **CPU temperature:** `k10temp` (`Tctl` in `/sys/class/hwmon`), not the ACPI
  `acpitz` zone (that one sits at a fake ~33 C on this laptop)

Walk speed follows CPU heat the same way the Mac build follows
`ProcessInfo.thermalState`:

| CPU package temp | Walk multiplier | Mac thermal state |
| --- | --- | --- |
| below 55 C | ×1.00 | nominal |
| 55–70 C | ×1.15 | fair |
| 70–85 C | ×1.35 | serious |
| 85 C and up | ×1.50 | critical |

If you run this on Intel, another AMD chip, or X11-only GNOME, sensors, overlay
click-through, and window-ledge landing will likely need changes.

## What it does

- Small always-on-top overlay follows fly #1 (top-down 3D body, same camera idea
  as the Mac SceneKit overlay).
- Cursor approach is looming input to LC4 / LPLC2; takeoff happens when the
  Giant Fiber actually spikes.
- Brain window: 23k FlyWire soma positions; click a region to stimulate it.
- Same connectome files as the original (`data/`, CC BY-NC 4.0, FlyWire FAFB v783).

Original source is MIT (Denis Shiryaev). This port is not commercial.

## Run

```sh
python3 desktop-fly            # desktop overlay
python3 desktop-fly --window   # ordinary window if the overlay gets in the way
python3 desktop-fly --simtest
python3 desktop-fly --behaviortest
python3 desktop-fly --demo-gif # rebuild assets/demo.gif (staged scene, not your desktop)
```

Brain window: click to stimulate. Keys: `P` pause, `E` escape test, `A`/`R`
add/remove fly, `S` scare, `Q` quit.

On GNOME + Wayland the compositor hides other windows' frames, so the fly cannot
perch on every window edge. Visible X11 window tops are still used as ledges.

Packages: `python3-numpy python3-pyglet python3-opengl python3-xlib`.
`--demo-gif` also needs `ffmpeg`.
