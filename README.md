# 🛣️ Road Intelligence

### Meridian Signal Studio

A computer vision platform for detecting and analyzing road lane markings in images, dashcam videos, and selected live camera feeds.

Road Intelligence combines image processing, machine learning models, and temporal tracking to estimate lane boundaries and present the results through an interactive web interface and downloadable analysis files.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [How It Works](#how-it-works)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Web Platform](#running-the-web-platform)
- [Using the Platform](#using-the-platform)
- [Command-Line Usage](#command-line-usage)
- [Output Files](#output-files)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Third-Party Licenses](#third-party-licenses)

---

## Overview

Detecting lane markings in real-world footage is challenging. Lighting changes, shadows, curves, rain, snow, fog, and worn road markings can all make the task more difficult.

Road Intelligence explores these challenges by processing road images, estimating the boundaries of the current lane, and tracking estimates across video frames.

The included **Meridian Signal Studio** web interface makes it possible to explore prepared footage, analyze a video, and view supported live camera feeds without working directly with the source code.

> **Safety notice:** This project is intended for research and demonstration. It is not a safety system or a substitute for driver attention and judgment.

---

## Features

### 🎥 Video analysis

- Upload a forward-facing dashcam video.
- Detect and visualize lane boundaries.
- View processing progress and the number of analyzed frames.
- Download the annotated video.
- Download frame-by-frame data as CSV.
- Download a processing summary as JSON.

### 🖼️ Image analysis

Process individual road images from the command line and generate an annotated image alongside analysis data.

### 🌦️ Prepared driving scenarios

Explore recorded footage in **Drive Studio**, including:

- Daylight and sunny conditions
- Nighttime
- Rain
- Snow
- Fog

### 📡 Live camera feeds

Use a webcam or select one of the public cameras configured in the project. Public feeds require an internet connection and depend on the availability of their sources.

### 📊 Evaluation reports

The **Benchmark** section displays development and evaluation reports included with the project. Results apply to their stated datasets and conditions; they do not guarantee performance on new footage.

### ⚙️ Configurable processing

Choose from multiple detectors, processing devices, temporal strategies, and uncertainty policies through the available interfaces.

---

## How It Works

The processing pipeline follows these general steps:

1. Read an image or decode video frames.
2. Extract visual evidence related to the road and lane markings.
3. Estimate the left and right lane boundaries.
4. Track and refine estimates across video frames.
5. Draw the results on the original image.
6. Save frame-level data and a summary report.

Depending on the selected configuration, the pipeline combines image processing, machine learning, geometric information, and methods for refining or recovering lane estimates.

In the displayed results, a solid line represents a measured estimate, while a dashed line represents an estimate with lower confidence. Some frames may have no estimate available.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Processing pipeline and local server |
| OpenCV | Image and video processing |
| NumPy | Numerical operations and arrays |
| PyTorch and Torchvision | Machine learning components |
| Pillow | Image handling |
| FFmpeg | Preparing playable video output |
| HTML, CSS, and JavaScript | Web interface |

---

## Project Structure
```text
Road Inteligence/
├── .gitignore
└── Road Inteligence/
├── main.py                    # Command-line processing
├── road_platform.py           # Web platform server and logic
├── roadvision.py              # Core detection and tracking structures
├── temporal.py                # Temporal processing
├── consensus.py               # Estimate aggregation and evaluation
├── trained_detector.py        # Trained-model detector
├── ensemble_detector.py       # Combined detection approaches
├── public_lanes.py            # Public-camera lane processing
├── requirements-runtime.txt   # Runtime dependencies
├── Run-Meridian.cmd           # Windows launcher
├── THIRD_PARTY_LICENSE.txt    # Third-party license information
├── assets/                    # Sample media
├── models/                    # Model-related files
├── output/                    # Samples, reports, and generated output
└── platform_ui/               # Web interface assets
