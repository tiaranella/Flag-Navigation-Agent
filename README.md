# Flag Navigation RL Agent

## About this project

This code is under development and is a prototype.

The idea came about after my friend, while playing his favorite game, told me that it would be cool if there was something that could level up on its own in the game. And I, as a good friend, offered to make his wish come true using machine learning (reinforcement learning).

![](./screenshot.jpg)

## Setup
1. Install dependencies:
   `pip install -r requirements.txt`

### **Key Features**
**Object Detection**:
   - Detects the tank, flag, enemy base, and home base using template matching.

**Reward Function**:
   - **+1** for moving closer to the flag.
   - **-0.1** for inefficiency (to discourage random movements).

**Action Space**:
   - Move forward/backward.
   - Rotate left/right (for precise navigation).

### **Train the Agent**:
   `python source/train.py`
