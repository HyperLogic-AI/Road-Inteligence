# 🛣️ Road Intelligence

### Intelligent Road and Lane Analysis with Computer Vision

**Road Intelligence**, presented through **Meridian Signal Studio**, is a computer vision project for detecting, tracking, and visualizing road lane boundaries in images, recorded videos, and selected live camera feeds.

The project combines classical image processing, machine learning components, geometric reasoning, and temporal tracking to explore how lane estimates can be produced and reviewed under different driving conditions.

---

## Table of Contents

- [About the Project](#about-the-project)
- [Highlights](#highlights)
- [The Problem](#the-problem)
- [How the System Works](#how-the-system-works)
- [Platform Modules](#platform-modules)
- [Supported Inputs](#supported-inputs)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Run with the Windows Launcher](#run-with-the-windows-launcher)
  - [Run Manually](#run-manually)
- [Using the Web Interface](#using-the-web-interface)
- [Command-Line Interface](#command-line-interface)
- [Processing Options](#processing-options)
- [Output Files](#output-files)
- [Local Processing and Storage](#local-processing-and-storage)
- [Performance and Evaluation](#performance-and-evaluation)
- [Limitations and Safety](#limitations-and-safety)
- [Troubleshooting](#troubleshooting)
- [Third-Party Licenses](#third-party-licenses)

---

## About the Project

Road Intelligence is a road-scene analysis project focused on identifying the boundaries of a vehicle’s lane and presenting the results in a form that can be inspected and analyzed.

The project provides two primary ways to work with the system:

1. **Meridian Signal Studio:** A local web interface for exploring prepared footage, analyzing uploaded videos, and using supported live camera sources.
2. **Command-line processing:** A Python interface for processing individual images and videos with configurable detection and tracking options.

The system is designed to make both the visual result and its supporting data accessible. In addition to annotated media, it can produce frame-by-frame CSV data and a JSON summary.

> **Safety notice:** This is a research and demonstration project. It is not a certified driver assistance system and must not be used as a substitute for a driver’s attention, judgment, or control of a vehicle.

---

## Highlights

| Capability | Description |
|---|---|
| Lane boundary detection | Estimates the left and right boundaries of a lane from road imagery. |
| Video tracking | Uses temporal information across frames to track and refine estimates. |
| Visual overlays | Draws lane estimates over input images and video. |
| Video analysis | Processes uploaded forward-facing road footage. |
| Image analysis | Processes individual images through the command line. |
| Live sources | Supports a webcam and selected configured public camera feeds. |
| Prepared scenarios | Includes clips representing different lighting and weather conditions. |
| Data export | Produces annotated media, frame-level CSV data, and a JSON summary. |
| Configurable processing | Provides several detector, device, and temporal processing options. |
| Local web interface | Runs a browser-based interface through a local Python server. |

---

## The Problem

Lane detection can become difficult when the visual evidence is incomplete or ambiguous. Real road footage may include:

- Faded or partially missing lane markings
- Shadows from vehicles, trees, or roadside structures
- Curves and changes in road geometry
- Different lane widths and road layouts
- Nighttime and changes in illumination
- Rain, snow, or fog
- Vehicles or objects covering parts of the road
- Low-quality or compressed video

Road Intelligence explores these conditions using several detection and tracking approaches. The platform also presents prepared examples so that results can be inspected in different scenarios.

---

## How the System Works

At a high level, the project processes road imagery through the following stages:
```text
Image / Video / Camera Feed
│
▼
Frame acquisition
│
▼
   Road and lane analysis
│
▼
   Lane boundary estimation
│
▼
 Tracking and temporal refinement
│
▼
Visualized result
│
▼
 Annotated media + CSV + JSON
