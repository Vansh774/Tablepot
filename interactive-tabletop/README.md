# Interactive Tabletop Projection POC

An interactive tabletop projection Proof of Concept (POC) application built with Python.

## Overview
This system uses a projector to display an interactive interface on a physical table, while a camera monitors the table surface. A Python-based processing pipeline tracks user hand and finger interactions and maps physical tabletop interactions back to the projected application workspace.

## System Architecture
The application architecture comprises the following modular components (to be implemented incrementally):

- **Camera Module (`src/camera.py`)**: Handles video stream input from the camera device.
- **Hand Tracker (`src/hand_tracker.py`)**: Leverages computer vision (MediaPipe) to detect hands and finger landmarks.
- **Calibration (`src/calibration.py`)**: Computes homography transformation matrix between camera and projector space.
- **Coordinate Mapper (`src/mapper.py`)**: Maps camera coordinates to projector screen space.
- **Game Engine (`src/game.py`)**: Manages interactive visuals, user interfaces, and game state.
- **Projector Controller (`src/projector.py`)**: Handles full-screen projector display output.
- **Main Controller (`src/main.py`)**: Pipeline entry point uniting video capture, processing, mapping, and display logic.

## Project Status & Stage
> [!NOTE]
> This project is being developed step-by-step. The current stage is **Stage 1: Development Environment Setup & Project Initialization**.

No tracking, calibration, or interactive logic has been implemented yet.

## Setup & Running

### Environment Setup
1. Create virtual environment:
   ```cmd
   python -m venv .venv
   ```
2. Activate virtual environment:
   - Windows (Command Prompt): `.venv\Scripts\activate.bat`
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
3. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```

### Execution
Run the application from the `interactive-tabletop` directory:
```cmd
.venv\Scripts\python.exe src/main.py
```
