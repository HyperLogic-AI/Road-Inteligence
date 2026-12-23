# 🛣️ Road Intelligence

### Road Lane Detection, Tracking, and Visual Analysis

**Road Intelligence** is a computer vision project for detecting and tracking road lane boundaries in images and videos. Its local web interface, **Meridian Signal Studio**, brings together prepared driving scenarios, video analysis, selected live camera feeds, and development reports.

The project combines classical image processing, learned detection components, geometric reasoning, and temporal processing to explore lane estimation under different road and visibility conditions.

> **Project status:** Research and demonstration  
> **Primary language:** Python  
> **Interface:** Local web application and command-line interface
> ###
> ---

## 🧠 Model Zoo & Download Setup

All pretrained model weights are hosted on **[GitHub Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases)**.

| Model Checkpoint | Target Task / Scenario | Direct Link |
| :--- | :--- | :---: |
| `culane_res18.pth` | Main CULane benchmark (day, night, shadows) | [Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases) |
| `ego-day-boundary.pth` | Urban & daylight lane boundary detection | [Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases) |
| `ego-night-boundary.pth` | Low-light, glare, and night scenarios | [Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases) |
| `road-specialist.pth` | Complex road geometry and intersections | [Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases) |

### Setup Instructions
1. Download the `.pth` files from the **[Releases](https://github.com/HyperLogic-AI/Road-Inteligence/releases)** tab.
2. Place them inside the `models/` directory in the project root:

```text
Road-Inteligence/
└── models/
    ├── culane_res18.pth
    ├── ego-day-boundary.pth
    ├── ego-night-boundary.pth
    └── road-specialist.pth

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Why Lane Detection Is Challenging](#why-lane-detection-is-challenging)
- [System Architecture](#system-architecture)
- [Detection and Tracking](#detection-and-tracking)
- [Meridian Signal Studio](#meridian-signal-studio)
- [Supported Inputs](#supported-inputs)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Web Platform](#running-the-web-platform)
- [Using the Web Platform](#using-the-web-platform)
- [Command-Line Usage](#command-line-usage)
- [Configuration Reference](#configuration-reference)
- [Output Files](#output-files)
- [Understanding Results](#understanding-results)
- [Model Files and Availability](#model-files-and-availability)
- [Local Server and Data Storage](#local-server-and-data-storage)
- [Evaluation and Performance](#evaluation-and-performance)
- [Limitations and Safety](#limitations-and-safety)
- [Troubleshooting](#troubleshooting)
- [Third-Party Licenses](#third-party-licenses)

---

## Overview

Road Intelligence analyzes road imagery and estimates the lane boundaries surrounding a vehicle’s reference position.

The project provides two main ways to interact with the processing system:

- **Meridian Signal Studio:** A browser-based interface served locally by Python.
- **Command-line interface:** Direct image and video processing with configurable options.

For recorded media, the processing pipeline can generate an annotated image or video, frame-by-frame data, and a JSON summary. The platform also includes prepared footage for exploring results in different conditions.

Road Intelligence is intended for research, development, and demonstrations. Its estimates should be inspected in the context of the input and the selected processing method.

---

## Key Features

### Lane detection and visualization

- Estimates left and right lane boundaries from road imagery.
- Displays the estimated lane area and center.
- Shows an image-space offset relative to a configurable vehicle reference point.
- Supports an OpenCV-based detector and several model-based detector configurations.

### Video tracking

- Tracks lane estimates across consecutive frames.
- Includes temporal smoothing, consensus, and recovery approaches.
- Can compare raw and tracked estimates side by side.
- Provides options for marking or withholding high-risk estimates.

### Interactive web interface

- Explores prepared driving clips.
- Analyzes uploaded video.
- Displays processing progress.
- Uses a webcam or selected configured public camera feeds.
- Displays available development and evaluation reports.

### Data export

- Annotated image or video
- Frame-by-frame CSV data
- Processing summary in JSON

### Configurable processing

- Automatic, CPU, or CUDA device selection
- Multiple detectors and temporal modes
- Configurable vehicle reference position
- Configurable uncertainty policy and risk threshold
- Optional model and checkpoint paths

---

## Why Lane Detection Is Challenging

Road imagery changes continuously. A lane detector may need to interpret scenes containing:

- Faded, broken, or partially missing lane markings
- Shadows from vehicles, trees, bridges, and buildings
- Curved roads and changing lane geometry
- Intersections and merging lanes
- Vehicles or obstacles covering road markings
- Nighttime or sudden lighting changes
- Rain, snow, and fog
- Video compression, motion blur, or low resolution

These conditions affect the evidence available in individual frames. Temporal processing can help make a sequence more stable, but it cannot guarantee that every estimate is correct.

---

## System Architecture

The project separates the user interface, local platform, and lane-processing components.
```text
┌─────────────────────────────────────────────┐
│                Input sources                │
│                                             │
│  Image  ·  Video  ·  Webcam  ·  Public feed │
└──────────────────────┬──────────────────────┘
│
▼
┌─────────────────────────────────────────────┐
│              Input handling                 │
│                                             │
│     File loading · Frame acquisition        │
└──────────────────────┬──────────────────────┘
│
▼
┌─────────────────────────────────────────────┐
│             Lane processing                 │
│                                             │
│  Detection · Geometry · Tracking · Recovery  │
└──────────────────────┬──────────────────────┘
│
▼
┌─────────────────────────────────────────────┐
│         Visualization and reporting         │
│                                             │
│  Overlay · Frame data · Summary metrics     │
└──────────────────────┬──────────────────────┘
│
▼
┌─────────────────────────────────────────────┐
│                   Output                    │
│                                             │
│   Annotated media · CSV · JSON · Live view   │
└─────────────────────────────────────────────┘
