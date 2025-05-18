import cv2
import numpy as np
import pyautogui
from config import SCREEN_WIDTH, SCREEN_HEIGHT, OBJECT_TEMPLATES

def capture_screen():
    """Capture the screen and return a grayscale image."""
    screenshot = pyautogui.screenshot()
    frame = np.array(screenshot)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def detect_object(template_path, threshold=0.7):
    """Detect an object on the screen using template matching."""
    template = cv2.imread(template_path, 0)
    frame_gray = capture_screen()
    result = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    
    if max_val > threshold:
        return True, max_loc
    return False, (0, 0)

def get_state():
    """Construct the state vector with positions of all relevant objects."""
    # Detect tank position
    tank_found, tank_pos = detect_object(OBJECT_TEMPLATES["tank"])
    tank_x = tank_pos[0] if tank_found else SCREEN_WIDTH // 2
    tank_y = tank_pos[1] if tank_found else SCREEN_HEIGHT // 2
    
    # Detect flag position
    flag_found, flag_pos = detect_object(OBJECT_TEMPLATES["flag"])
    flag_x = flag_pos[0] if flag_found else 0
    flag_y = flag_pos[1] if flag_found else 0
    
    # Detect enemy base position
    enemy_found, enemy_pos = detect_object(OBJECT_TEMPLATES["enemy_base"])
    enemy_x = enemy_pos[0] if enemy_found else 0
    enemy_y = enemy_pos[1] if enemy_found else 0
    
    # Detect home base position
    home_found, home_pos = detect_object(OBJECT_TEMPLATES["home_base"])
    home_x = home_pos[0] if home_found else SCREEN_WIDTH // 2
    home_y = home_pos[1] if home_found else SCREEN_HEIGHT // 2
    
    return np.array([tank_x, tank_y, flag_x, flag_y, enemy_x, enemy_y, home_x, home_y])

def calculate_reward(state):
    """Reward function for capturing the flag and returning to base."""
    tank_x, tank_y, flag_x, flag_y, enemy_x, enemy_y, home_x, home_y = state
    
    # Reward for moving closer to the flag (if not captured)
    if flag_x != 0:
        distance_to_flag = np.sqrt((tank_x - flag_x)**2 + (tank_y - flag_y)**2)
        flag_reward = 1.0 if distance_to_flag < 100 else -0.1
    else:
        flag_reward = 0.0
    
    # Reward for returning the flag to home base (flag_x == 0 means captured)
    distance_to_home = np.sqrt((tank_x - home_x)**2 + (tank_y - home_y)**2)
    home_reward = 10.0 if (flag_x == 0 and distance_to_home < 50) else 0.0
    
    # Penalty for collisions (add logic if detectable)
    collision_penalty = 0.0  # Implement collision detection if needed
    
    return flag_reward + home_reward - collision_penalty

'''

from config import FLAG_TEMPLATE_PATHS, SCREEN_WIDTH, SCREEN_HEIGHT

def capture_screen(region=None):
    """Capture a screenshot of the screen (or a specific region)."""
    screenshot = pyautogui.screenshot(region=region)
    frame = np.array(screenshot)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

def detect_flag(template_path, debug=False):
    """Detect a flag in the screen using template matching."""
    template = cv2.imread(template_path, 0)
    frame_gray = capture_screen()
    result = cv2.matchTemplate(frame_gray, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)
    
    if debug:
        # Draw a rectangle around the detected flag (for visualization)
        h, w = template.shape
        top_left = max_loc
        bottom_right = (top_left[0] + w, top_left[1] + h)
        cv2.rectangle(frame_gray, top_left, bottom_right, 255, 2)
        cv2.imshow("Flag Detection", frame_gray)
        cv2.waitKey(1)
    
    if max_val > 0.7:
        flag_x, flag_y = max_loc[0], max_loc[1]
        return np.array([flag_x, flag_y, SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2])
    return np.array([0, 0, SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2])  # Default if not found

def calculate_reward(new_state):
    """Reward function based on proximity to the flag."""
    flag_x, flag_y = new_state[0], new_state[1]
    center_x, center_y = new_state[2], new_state[3]
    distance = np.sqrt((flag_x - center_x)**2 + (flag_y - center_y)**2)
    return 1.0 if distance < 100 else -0.1

'''