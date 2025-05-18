# --- Environment
import torch

SCREEN_WIDTH, SCREEN_HEIGHT = 1920, 1080  # Adjust to your screen resolution
OBJECT_TEMPLATES = {
    "tank": "images/tank.png",
    "flag": "images/flag.png",
    "enemy_base": "images/enemy_base.png",
    "home_base": "images/home_base.png"
}

# --- Neural Network
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
STATE_SIZE = 8  # [tank_x, tank_y, flag_x, flag_y, enemy_x, enemy_y, home_x, home_y]
ACTION_SIZE = 4  # Move Forward, Move Backward, Rotate Left, Rotate Right

# --- Hyperparameters
EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY = 0.995
GAMMA = 0.99
LEARNING_RATE = 0.001
BATCH_SIZE = 32
REPLAY_MEMORY_SIZE = 10000
EPISODES = 5000