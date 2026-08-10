"""
Phase 07: Interactive Neural Brain & Synaptic Circuit Inspector

A visual laboratory where you can:
1. Drag the Goat, Grass, or Tiger with your mouse to create custom sensory scenarios.
2. Watch the 90 synaptic wires and nerve nodes light up in real-time.
3. Test 1-key scenario presets [1, 2, 3, 4] and swap between Random & Heuristic brains [R, H].
"""

import math
import sys
import warnings
import numpy as np

# Safe UTF-8 console output on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

warnings.filterwarnings("ignore", category=UserWarning, module="pygame")
import pygame

from neural_net import NeuralNet


def create_hand_tuned_brain() -> NeuralNet:
    """
    Creates a calibrated 90-weight brain that knows how to
    steer towards grass and evade tigers with balanced thresholds.
    """
    brain = NeuralNet(input_dim=8, hidden_dim=8, output_dim=2)
    brain.w1.fill(0.0)
    brain.b1.fill(0.0)
    brain.w2.fill(0.0)
    brain.b2.fill(0.0)

    # Hidden Node 0: "Grass Turn Right" detector (fires if grass angle is positive)
    brain.w1[0, 1] = 2.0   # input[1] = grass_angle
    brain.w2[0, 0] = 1.2   # output[0] (steering) receives positive turn from Node 0

    # Hidden Node 1: "Grass Turn Left" detector (fires if grass angle is negative)
    brain.w1[1, 1] = -2.0
    brain.w2[0, 1] = -1.2  # output[0] receives negative turn from Node 1

    # Hidden Node 2: "Tiger Evasion Right" detector (triggers only when tiger is close < 0.40 and on right)
    brain.w1[2, 2] = -4.0  # tiger dist (small = close)
    brain.w1[2, 3] = 2.0   # tiger on right
    brain.b1[2] = 0.2
    brain.w2[0, 2] = -2.5  # steer hard left away from tiger

    # Hidden Node 3: "Tiger Evasion Left" detector (triggers when tiger close on left)
    brain.w1[3, 2] = -4.0
    brain.w1[3, 3] = -2.0
    brain.b1[3] = 0.2
    brain.w2[0, 3] = 2.5   # steer hard right

    # Hidden Node 4: "Throttle / Sprint" detector (boosts speed when food close)
    brain.w1[4, 0] = -1.2
    brain.b1[4] = 0.6
    brain.b2[1] = 0.8
    brain.w2[1, 4] = 1.0

    return brain


class BrainInspectorApp:
    def __init__(self, width: int = 1200, height: int = 750):
        self.width = width
        self.height = height
        self.split_x = 520

        pygame.init()
        pygame.font.init()
        pygame.display.set_caption("Phase 07: The 90-Knob Brain Inspector (Neural Networks from Scratch)")
        self.screen = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()

        self.title_font = pygame.font.SysFont("Segoe UI", 16, bold=True)
        self.font = pygame.font.SysFont("Segoe UI", 13, bold=True)
        self.small_font = pygame.font.SysFont("Segoe UI", 11)
        self.tiny_font = pygame.font.SysFont("Segoe UI", 10)

        # Sandbox Entity Positions
        self.goat_pos = np.array([240.0, 350.0])
        self.goat_heading = 0.0
        self.grass_pos = np.array([380.0, 260.0])
        self.tiger_pos = np.array([340.0, 440.0])
        self.energy = 85.0
        self.max_vision = 220.0

        # Current Brain
        self.brain = create_hand_tuned_brain()
        self.brain_mode_name = "Hand-Tuned Heuristic Brain"

        self.dragged_entity = None

    def get_sensory_vector(self) -> np.ndarray:
        diff_g = self.grass_pos - self.goat_pos
        dist_g = np.linalg.norm(diff_g)
        norm_dist_g = min(1.0, dist_g / self.max_vision)
        angle_g = math.atan2(diff_g[1], diff_g[0]) - self.goat_heading
        while angle_g > math.pi: angle_g -= 2 * math.pi
        while angle_g < -math.pi: angle_g += 2 * math.pi
        norm_angle_g = angle_g / math.pi

        diff_t = self.tiger_pos - self.goat_pos
        dist_t = np.linalg.norm(diff_t)
        norm_dist_t = min(1.0, dist_t / self.max_vision)
        angle_t = math.atan2(diff_t[1], diff_t[0]) - self.goat_heading
        while angle_t > math.pi: angle_t -= 2 * math.pi
        while angle_t < -math.pi: angle_t += 2 * math.pi
        norm_angle_t = angle_t / math.pi

        norm_energy = self.energy / 150.0
        norm_wall_x = min(self.goat_pos[0], self.split_x - self.goat_pos[0]) / (self.split_x / 2.0)
        norm_wall_y = min(self.goat_pos[1], self.height - self.goat_pos[1]) / (self.height / 2.0)
        norm_speed = 0.5

        return np.array([
            norm_dist_g, norm_angle_g,
            norm_dist_t, norm_angle_t,
            norm_energy, norm_wall_x, norm_wall_y, norm_speed
        ], dtype=np.float64)

    def run(self):
        running = True
        while running:
            mouse_pos = np.array(pygame.mouse.get_pos(), dtype=np.float64)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_1:
                        self.grass_pos = self.goat_pos + np.array([120.0, -40.0])
                        self.tiger_pos = np.array([100.0, 550.0])
                    elif event.key == pygame.K_2:
                        self.tiger_pos = self.goat_pos + np.array([80.0, 70.0])
                        self.grass_pos = self.goat_pos + np.array([140.0, -100.0])
                    elif event.key == pygame.K_3:
                        self.grass_pos = self.goat_pos + np.array([160.0, 0.0])
                        self.tiger_pos = self.goat_pos + np.array([80.0, 0.0])
                    elif event.key == pygame.K_4:
                        self.energy = 7.5
                    elif event.key == pygame.K_h:
                        self.brain = create_hand_tuned_brain()
                        self.brain_mode_name = "Hand-Tuned Heuristic Brain"
                    elif event.key == pygame.K_r:
                        self.brain = NeuralNet(8, 8, 2)
                        self.brain_mode_name = "Random Untrained Brain (90 Knobs)"

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        if np.linalg.norm(mouse_pos - self.goat_pos) < 25:
                            self.dragged_entity = "goat"
                        elif np.linalg.norm(mouse_pos - self.grass_pos) < 25:
                            self.dragged_entity = "grass"
                        elif np.linalg.norm(mouse_pos - self.tiger_pos) < 25:
                            self.dragged_entity = "tiger"

                elif event.type == pygame.MOUSEBUTTONUP:
                    self.dragged_entity = None

            if self.dragged_entity == "goat" and mouse_pos[0] < self.split_x - 30:
                self.goat_pos = mouse_pos.copy()
            elif self.dragged_entity == "grass" and mouse_pos[0] < self.split_x - 30:
                self.grass_pos = mouse_pos.copy()
            elif self.dragged_entity == "tiger" and mouse_pos[0] < self.split_x - 30:
                self.tiger_pos = mouse_pos.copy()

            obs = self.get_sensory_vector()
            actions = self.brain.forward(obs)
            self._render_all(obs, actions)
            self.clock.tick(60)

        pygame.quit()

    def _render_all(self, obs: np.ndarray, actions: np.ndarray):
        self.screen.fill((16, 20, 28))
        self._render_sandbox(obs)
        pygame.draw.line(self.screen, (45, 55, 72), (self.split_x, 0), (self.split_x, self.height), 2)
        self._render_neural_board(obs, actions)
        pygame.display.flip()

    def _render_sandbox(self, obs: np.ndarray):
        title = self.title_font.render("1. PHYSICAL SANDBOX (Drag items!)", True, (241, 196, 15))
        self.screen.blit(title, (15, 12))

        gx, gy = int(self.goat_pos[0]), int(self.goat_pos[1])
        fx, fy = int(self.grass_pos[0]), int(self.grass_pos[1])
        tx, ty = int(self.tiger_pos[0]), int(self.tiger_pos[1])

        vis_r = int(self.max_vision)
        s = pygame.Surface((vis_r * 2, vis_r * 2), pygame.SRCALPHA)
        pygame.draw.circle(s, (52, 152, 219, 18), (vis_r, vis_r), vis_r)
        pygame.draw.circle(s, (52, 152, 219, 60), (vis_r, vis_r), vis_r, width=1)
        self.screen.blit(s, (gx - vis_r, gy - vis_r))

        pygame.draw.line(self.screen, (241, 196, 15, 140), (gx, gy), (fx, fy), 1)
        pygame.draw.line(self.screen, (231, 76, 60, 160), (gx, gy), (tx, ty), 1)

        pygame.draw.circle(self.screen, (46, 204, 113), (fx, fy), 10)
        pygame.draw.circle(self.screen, (255, 255, 255), (fx, fy), 10, width=2)
        f_lbl = self.small_font.render("Grass", True, (46, 204, 113))
        self.screen.blit(f_lbl, (fx - 15, fy + 14))

        pygame.draw.circle(self.screen, (231, 76, 60), (tx, ty), 12)
        pygame.draw.circle(self.screen, (255, 255, 255), (tx, ty), 12, width=2)
        t_lbl = self.small_font.render("Tiger", True, (231, 76, 60))
        self.screen.blit(t_lbl, (tx - 14, ty + 15))

        pygame.draw.circle(self.screen, (52, 152, 219), (gx, gy), 10)
        pygame.draw.circle(self.screen, (255, 255, 255), (gx, gy), 10, width=2)
        nx = gx + int(16 * math.cos(self.goat_heading))
        ny = gy + int(16 * math.sin(self.goat_heading))
        pygame.draw.line(self.screen, (255, 255, 255), (gx, gy), (nx, ny), 3)
        g_lbl = self.font.render("Goat", True, (220, 235, 255))
        self.screen.blit(g_lbl, (gx - 14, gy - 24))

        y_bot = self.height - 110
        pygame.draw.rect(self.screen, (22, 27, 38), (10, y_bot, self.split_x - 20, 95), border_radius=6)
        presets_t = self.font.render("Scenario Hotkeys:", True, (241, 196, 15))
        self.screen.blit(presets_t, (20, y_bot + 8))
        self.screen.blit(self.small_font.render("[1] Grass Ahead    [2] Tiger on Right    [3] Tiger Blocking Grass", True, (200, 210, 225)), (20, y_bot + 32))
        self.screen.blit(self.small_font.render("[4] Starving (5%)  [H] Hand-Tuned Brain   [R] Random Brain (90 Knobs)", True, (200, 210, 225)), (20, y_bot + 52))
        self.screen.blit(self.tiny_font.render(f"Active Brain: {self.brain_mode_name}", True, (46, 204, 113)), (20, y_bot + 74))

    def _render_neural_board(self, obs: np.ndarray, actions: np.ndarray):
        t = self.title_font.render("2. THE 90-KNOB BRAIN CIRCUIT (Live Synapses)", True, (241, 196, 15))
        self.screen.blit(t, (self.split_x + 15, 12))

        in_x = self.split_x + 130
        hid_x = self.split_x + 360
        out_x = self.split_x + 570

        in_ys = [80 + i * 55 for i in range(8)]
        hid_ys = [80 + i * 55 for i in range(8)]
        out_ys = [220, 360]

        for i in range(8):
            for h in range(8):
                w_val = self.brain.w1[h, i]
                if abs(w_val) > 0.05:
                    alpha = min(200, int(abs(w_val) * 70) + 30)
                    color = (52, 152, 219, alpha) if w_val > 0 else (231, 76, 60, alpha)
                    thick = max(1, min(3, int(abs(w_val) * 1.5)))
                    pygame.draw.line(self.screen, color[:3], (in_x, in_ys[i]), (hid_x, hid_ys[h]), thick)

        for h in range(8):
            for o in range(2):
                w_val = self.brain.w2[o, h]
                if abs(w_val) > 0.05:
                    alpha = min(220, int(abs(w_val) * 80) + 40)
                    color = (52, 152, 219, alpha) if w_val > 0 else (231, 76, 60, alpha)
                    thick = max(1, min(4, int(abs(w_val) * 1.5)))
                    pygame.draw.line(self.screen, color[:3], (hid_x, hid_ys[h]), (out_x, out_ys[o]), thick)

        for i in range(8):
            val = obs[i]
            glow = max(0.0, min(1.0, (val + 1.0) / 2.0 if i in [1, 3] else val))
            node_col = (int(40 + glow * 180), int(140 + glow * 100), int(200 + glow * 55))
            pygame.draw.circle(self.screen, node_col, (in_x, in_ys[i]), 13)
            pygame.draw.circle(self.screen, (255, 255, 255), (in_x, in_ys[i]), 13, width=1)
            lbl = self.small_font.render(f"{NeuralNet.INPUT_LABELS[i]}: {val:+.2f}", True, (210, 225, 245))
            self.screen.blit(lbl, (in_x - lbl.get_width() - 12, in_ys[i] - 7))

        for h in range(8):
            act = self.brain.last_hidden[h]
            glow = min(1.0, act / 3.0)
            node_col = (int(30 + glow * 30), int(50 + glow * 200), int(80 + glow * 60))
            pygame.draw.circle(self.screen, node_col, (hid_x, hid_ys[h]), 14)
            pygame.draw.circle(self.screen, (200, 230, 200), (hid_x, hid_ys[h]), 14, width=1)
            h_lbl = self.small_font.render(f"H{h}: {act:.2f}", True, (220, 240, 220))
            self.screen.blit(h_lbl, (hid_x + 18, hid_ys[h] - 7))

        steer_val = actions[0]
        throttle_val = actions[1]

        s_glow = abs(steer_val)
        s_col = (int(200 * s_glow + 50), int(180 * s_glow + 50), 240)
        pygame.draw.circle(self.screen, s_col, (out_x, out_ys[0]), 16)
        pygame.draw.circle(self.screen, (255, 255, 255), (out_x, out_ys[0]), 16, width=2)
        s_text = "Steer: LEFT" if steer_val < -0.1 else ("Steer: RIGHT" if steer_val > 0.1 else "Steer: STRAIGHT")
        s_lbl = self.font.render(f"{s_text} ({steer_val:+.2f})", True, (241, 196, 15))
        self.screen.blit(s_lbl, (out_x - s_lbl.get_width() // 2, out_ys[0] + 20))

        t_glow = throttle_val
        t_col = (int(46 + t_glow * 180), int(204 * t_glow + 40), 113)
        pygame.draw.circle(self.screen, t_col, (out_x, out_ys[1]), 16)
        pygame.draw.circle(self.screen, (255, 255, 255), (out_x, out_ys[1]), 16, width=2)
        t_lbl = self.font.render(f"Throttle: {throttle_val * 100:.0f}%", True, (46, 204, 113))
        self.screen.blit(t_lbl, (out_x - t_lbl.get_width() // 2, out_ys[1] + 20))

        y_box = self.height - 130
        pygame.draw.rect(self.screen, (22, 27, 38), (self.split_x + 20, y_box, self.width - self.split_x - 40, 110), border_radius=6)
        self.screen.blit(self.font.render("Live Motor Output Gauges:", True, (241, 196, 15)), (self.split_x + 35, y_box + 10))

        bar_w = 200
        bar_x = self.split_x + 160
        bar_y = y_box + 42
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, bar_y, bar_w, 14), border_radius=3)
        needle_x = bar_x + int((steer_val + 1.0) / 2.0 * bar_w)
        pygame.draw.circle(self.screen, (241, 196, 15), (needle_x, bar_y + 7), 8)
        self.screen.blit(self.small_font.render("Steer (Tanh):", True, (200, 210, 225)), (self.split_x + 35, bar_y - 2))
        self.screen.blit(self.small_font.render("◀ LEFT", True, (150, 160, 180)), (bar_x - 45, bar_y - 2))
        self.screen.blit(self.small_font.render("RIGHT ▶", True, (150, 160, 180)), (bar_x + bar_w + 10, bar_y - 2))

        bar_y2 = y_box + 74
        pygame.draw.rect(self.screen, (40, 45, 60), (bar_x, bar_y2, bar_w, 14), border_radius=3)
        pygame.draw.rect(self.screen, (46, 204, 113), (bar_x, bar_y2, int(throttle_val * bar_w), 14), border_radius=3)
        self.screen.blit(self.small_font.render("Throttle (Sigmoid):", True, (200, 210, 225)), (self.split_x + 35, bar_y2 - 2))


def main():
    app = BrainInspectorApp(width=1200, height=750)
    app.run()


if __name__ == "__main__":
    main()
