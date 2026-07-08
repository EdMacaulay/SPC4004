import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import random
from heapq import heappush, heappop

# ---------------------
# 1. Generate solvable maze using DFS
# ---------------------

w, h = 21, 21  # Maze dimensions (odd numbers work best)
maze = np.ones((h, w), dtype=int)

def carve(x, y):
    """Recursive DFS to carve passages."""
    dirs = [(2,0), (-2,0), (0,2), (0,-2)]
    random.shuffle(dirs)
    for dx, dy in dirs:
        nx, ny = x + dx, y + dy
        if 1 <= nx < h-1 and 1 <= ny < w-1 and maze[nx, ny] == 1:
            maze[nx - dx//2, ny - dy//2] = 0
            maze[nx, ny] = 0
            carve(nx, ny)

maze[1, 1] = 0
carve(1, 1)

start = (1, 1)
goal = (h-2, w-2)
maze[goal] = 0

# ---------------------
# 2. A* pathfinding
# ---------------------

def heuristic(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])

def astar(maze, start, goal):
    h, w = maze.shape
    open_list = []
    heappush(open_list, (0, start))
    came_from = {}
    g_score = {start: 0}

    while open_list:
        _, current = heappop(open_list)

        if current == goal:
            path = [current]
            while current in came_from:
                current = came_from[current]
                path.append(current)
            return path[::-1]

        for dx, dy in [(1,0), (-1,0), (0,1), (0,-1)]:
            nx, ny = current[0] + dx, current[1] + dy

            if 0 <= nx < h and 0 <= ny < w and maze[nx, ny] == 0:
                tentative_g = g_score[current] + 1
                if (nx, ny) not in g_score or tentative_g < g_score[(nx, ny)]:
                    g_score[(nx, ny)] = tentative_g
                    f = tentative_g + heuristic((nx, ny), goal)
                    heappush(open_list, (f, (nx, ny)))
                    came_from[(nx, ny)] = current

    return None

path = astar(maze, start, goal)

# ---------------------
# 3. Visualise and save as PNG
# ---------------------

img = np.zeros((h, w, 3), dtype=np.uint8)
img[maze == 1] = [0, 0, 0]       # walls black
img[maze == 0] = [255, 255, 255] # pathways white

if path:
    for x, y in path:
        img[x, y] = [255, 0, 0]  # path in red

plt.figure(figsize=(6, 6))
plt.imshow(img)
plt.axis('off')
plt.savefig('maze_astar.png', bbox_inches='tight')

print("Saved maze_astar.png")