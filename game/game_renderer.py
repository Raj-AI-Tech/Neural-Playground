"""Procedural atmospheric world and original bird renderer."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import pygame

from game.bird import Bird
from game.environment import FlappyEnvironment
from game.pipe import PipePair
from ui.theme import THEME


@dataclass
class _Particle:
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    life: float = 0.0
    max_life: float = 0.4
    size: float = 4.0
    color: tuple[int, int, int] = (255, 255, 255)
    active: bool = False


class GameRenderer:
    """Renders the layered world, pipes, bird, and visual effects onto the logical surface."""

    MAX_PARTICLES = 48

    def __init__(
        self,
        world_width: int = 1280,
        world_height: int = 720,
        ground_height: int = 96,
        pipe_width: int = 76,
    ) -> None:
        self.world_width = int(world_width)
        self.world_height = int(world_height)
        self.ground_height = int(ground_height)
        self.ground_y = self.world_height - self.ground_height
        self.pipe_width = int(pipe_width)

        self.visual_effects = True
        self._ambient_time = 0.0

        # Pre-rendered background & terrain layers for zero per-frame allocations
        self._sky_surface = self._build_sky_surface()
        self._far_clouds = self._build_cloud_layer(seed=101, count=6, scale=1.0, alpha=165)
        self._near_clouds = self._build_cloud_layer(seed=202, count=5, scale=1.25, alpha=210)
        self._far_hills = self._build_hill_layer(
            height=190,
            color=THEME.HILL_FAR,
            highlight=(156, 198, 224),
            amp1=42.0,
            amp2=18.0,
            phase=0.4,
        )
        self._mid_hills = self._build_hill_layer(
            height=145,
            color=THEME.HILL_MID,
            highlight=(108, 178, 174),
            amp1=30.0,
            amp2=14.0,
            phase=1.8,
        )
        self._near_hills = self._build_hill_layer(
            height=105,
            color=THEME.HILL_NEAR,
            highlight=(82, 172, 136),
            amp1=22.0,
            amp2=10.0,
            phase=3.1,
        )
        self._ground_tile = self._build_ground_tile()
        pipe_body_strip = self._build_pipe_strip(self.pipe_width)
        self._pipe_body_full = pygame.transform.scale(
            pipe_body_strip,
            (self.pipe_width, self.ground_y),
        )
        pipe_cap_strip = self._build_pipe_strip(self.pipe_width + 10)
        self._pipe_cap_full = pygame.transform.scale(
            pipe_cap_strip,
            (self.pipe_width + 10, 26),
        )
        self._particle_scratch = pygame.Surface((24, 24), pygame.SRCALPHA)

        # Reusable bird drawing surface
        self._bird_canvas = pygame.Surface((88, 88), pygame.SRCALPHA)

        # Fixed-size particle pool
        self._particles = [_Particle() for _ in range(self.MAX_PARTICLES)]
        self._rng = random.Random(77)

    def _build_sky_surface(self) -> pygame.Surface:
        surf = pygame.Surface((self.world_width, self.ground_y))
        for y in range(self.ground_y):
            t = y / max(1, self.ground_y - 1)
            if t < 0.55:
                local_t = t / 0.55
                c1, c2 = THEME.SKY_TOP, THEME.SKY_MID
            else:
                local_t = (t - 0.55) / 0.45
                c1, c2 = THEME.SKY_MID, THEME.SKY_HORIZON
            color = tuple(int(c1[i] + (c2[i] - c1[i]) * local_t) for i in range(3))
            pygame.draw.line(surf, color, (0, y), (self.world_width, y))

        # Soft atmospheric sun glow
        sun_center = (int(self.world_width * 0.80), int(self.ground_y * 0.24))
        glow = pygame.Surface((320, 320), pygame.SRCALPHA)
        for radius, alpha in ((150, 18), (110, 28), (74, 48), (44, 115), (26, 220)):
            pygame.draw.circle(glow, (*THEME.SUN_CORE, alpha), (160, 160), radius)
        surf.blit(glow, (sun_center[0] - 160, sun_center[1] - 160))
        return surf

    def _build_cloud_layer(
        self,
        seed: int,
        count: int,
        scale: float,
        alpha: int,
    ) -> pygame.Surface:
        rng = random.Random(seed)
        surf = pygame.Surface((self.world_width, 220), pygame.SRCALPHA)
        for i in range(count):
            cx = int((i + 0.5) * (self.world_width / count) + rng.uniform(-30, 30))
            cy = int(rng.uniform(55, 145))
            w = int(rng.uniform(110, 165) * scale)
            h = int(rng.uniform(34, 48) * scale)
            self._draw_cloud_cluster(surf, cx, cy, w, h, alpha)
            # Wrap edges seamlessly across tile boundary
            if cx - w < 0:
                self._draw_cloud_cluster(surf, cx + self.world_width, cy, w, h, alpha)
            if cx + w > self.world_width:
                self._draw_cloud_cluster(surf, cx - self.world_width, cy, w, h, alpha)
        return surf

    @staticmethod
    def _draw_cloud_cluster(
        surf: pygame.Surface,
        cx: int,
        cy: int,
        w: int,
        h: int,
        alpha: int,
    ) -> None:
        # Soft shaded bottom puff + bright top puffs
        shadow_col = (214, 232, 246, int(alpha * 0.78))
        bright_col = (252, 254, 255, alpha)
        pygame.draw.ellipse(surf, shadow_col, pygame.Rect(cx - w // 2, cy - h // 4, w, h))
        puffs = [
            (-w * 0.28, -h * 0.12, w * 0.42, h * 0.85),
            (-w * 0.02, -h * 0.34, w * 0.48, h * 1.05),
            (w * 0.25, -h * 0.08, w * 0.38, h * 0.80),
        ]
        for ox, oy, pw, ph in puffs:
            pygame.draw.ellipse(
                surf,
                bright_col,
                pygame.Rect(int(cx + ox - pw / 2), int(cy + oy - ph / 2), int(pw), int(ph)),
            )

    def _build_hill_layer(
        self,
        height: int,
        color: tuple[int, int, int],
        highlight: tuple[int, int, int],
        amp1: float,
        amp2: float,
        phase: float,
    ) -> pygame.Surface:
        surf = pygame.Surface((self.world_width, height), pygame.SRCALPHA)
        pts: list[tuple[int, int]] = [(0, height)]
        ridge: list[tuple[int, int]] = []
        base_y = height * 0.48
        step = 16
        for x in range(0, self.world_width + step, step):
            theta = (x / self.world_width) * 2.0 * math.pi
            y = (
                base_y
                + math.sin(theta * 2.0 + phase) * amp1
                + math.cos(theta * 5.0 - phase * 0.6) * amp2
            )
            clamped_y = int(max(6, min(height - 6, y)))
            pts.append((x, clamped_y))
            ridge.append((x, clamped_y))
        pts.append((self.world_width, height))
        pygame.draw.polygon(surf, color, pts)
        if len(ridge) > 1:
            pygame.draw.lines(surf, highlight, False, ridge, 3)
        return surf

    def _build_ground_tile(self) -> pygame.Surface:
        surf = pygame.Surface((self.world_width, self.ground_height))
        surf.fill(THEME.GROUND_EARTH_MAIN)

        # Top earth band
        pygame.draw.rect(surf, THEME.GROUND_EARTH_TOP, pygame.Rect(0, 18, self.world_width, 20))

        # Diagonal repeating terrain pattern for clear motion cue
        stripe_w = 40
        for x in range(-40, self.world_width + 40, stripe_w):
            pts = [(x, 22), (x + 18, 22), (x + 6, 46), (x - 12, 46)]
            pygame.draw.polygon(surf, THEME.GROUND_STRIPE, pts)

        # Crisp layered grass strip
        pygame.draw.rect(surf, THEME.GROUND_GRASS_SHADOW, pygame.Rect(0, 14, self.world_width, 7))
        pygame.draw.rect(surf, THEME.GROUND_GRASS_MAIN, pygame.Rect(0, 3, self.world_width, 13))
        pygame.draw.rect(surf, THEME.GROUND_GRASS_TOP, pygame.Rect(0, 0, self.world_width, 4))

        # Subtle grass notches
        for x in range(0, self.world_width, 32):
            pygame.draw.line(surf, THEME.GROUND_GRASS_TOP, (x, 4), (x + 12, 4), 2)
        return surf

    @staticmethod
    def _build_pipe_strip(width: int) -> pygame.Surface:
        """Build a 1px-tall cylindrical gradient strip stretched vertically for fast pipe rendering."""
        strip = pygame.Surface((width, 1))
        for x in range(width):
            u = x / max(1, width - 1)
            if u < 0.14:
                t = u / 0.14
                c1, c2 = THEME.PIPE_DARK, THEME.PIPE_MID
            elif u < 0.30:
                t = (u - 0.14) / 0.16
                c1, c2 = THEME.PIPE_MID, THEME.PIPE_HIGHLIGHT
            elif u < 0.44:
                t = (u - 0.30) / 0.14
                c1, c2 = THEME.PIPE_HIGHLIGHT, THEME.PIPE_LIGHT
            elif u < 0.72:
                t = (u - 0.44) / 0.28
                c1, c2 = THEME.PIPE_LIGHT, THEME.PIPE_MID
            else:
                t = (u - 0.72) / 0.28
                c1, c2 = THEME.PIPE_MID, THEME.PIPE_DARK
            col = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
            strip.set_at((x, 0), col)
        return strip

    def spawn_jump_particles(self, x: float, y: float) -> None:
        """Emit soft aerodynamic feather/air particles on jump."""
        if not self.visual_effects:
            return
        self._emit_burst(x - 10, y + 6, count=6, speed_range=(50, 130), color=(224, 248, 255))

    def spawn_score_particles(self, x: float, y: float) -> None:
        """Emit cyan/gold milestone sparkles when clearing a pipe."""
        if not self.visual_effects:
            return
        self._emit_burst(x, y, count=10, speed_range=(70, 170), color=THEME.CYAN_BRIGHT)

    def spawn_impact_particles(self, x: float, y: float) -> None:
        """Emit collision burst particles."""
        if not self.visual_effects:
            return
        self._emit_burst(x, y, count=14, speed_range=(90, 240), color=(255, 196, 92))

    def _emit_burst(
        self,
        x: float,
        y: float,
        count: int,
        speed_range: tuple[float, float],
        color: tuple[int, int, int],
    ) -> None:
        spawned = 0
        for p in self._particles:
            if not p.active:
                angle = self._rng.uniform(0.0, 2.0 * math.pi)
                speed = self._rng.uniform(*speed_range)
                p.x = x
                p.y = y
                p.vx = math.cos(angle) * speed - 40.0
                p.vy = math.sin(angle) * speed
                p.max_life = self._rng.uniform(0.28, 0.52)
                p.life = p.max_life
                p.size = self._rng.uniform(2.5, 5.5)
                p.color = color
                p.active = True
                spawned += 1
                if spawned >= count:
                    break

    def update_effects(self, dt: float) -> None:
        """Advance ambient cloud drift and particle pool."""
        self._ambient_time += dt
        if not self.visual_effects:
            for p in self._particles:
                p.active = False
            return

        for p in self._particles:
            if not p.active:
                continue
            p.life -= dt
            if p.life <= 0.0:
                p.active = False
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vy += 260.0 * dt

    def clear_particles(self) -> None:
        for p in self._particles:
            p.active = False

    def render_world(
        self,
        surface: pygame.Surface,
        env: FlappyEnvironment,
        scroll_offset: float | None = None,
        show_bird: bool = True,
    ) -> None:
        """Render sky, parallax layers, pipes, terrain, particles, and the bird."""
        scroll = env.world_scroll_x if scroll_offset is None else scroll_offset

        # 1. Sky gradient & sun
        surface.blit(self._sky_surface, (0, 0))

        # 2. Parallax clouds (gentle drift even when idling)
        far_cloud_x = (scroll * 0.08 + self._ambient_time * 10.0) % self.world_width
        near_cloud_x = (scroll * 0.16 + self._ambient_time * 18.0) % self.world_width
        self._blit_wrapped(surface, self._far_clouds, far_cloud_x, 26)
        self._blit_wrapped(surface, self._near_clouds, near_cloud_x, 72)

        # 3. Layered parallax hills
        self._blit_wrapped(surface, self._far_hills, (scroll * 0.18) % self.world_width, self.ground_y - 185)
        self._blit_wrapped(surface, self._mid_hills, (scroll * 0.34) % self.world_width, self.ground_y - 140)
        self._blit_wrapped(surface, self._near_hills, (scroll * 0.55) % self.world_width, self.ground_y - 100)

        # 4. Pipes
        for pipe in env.pipe_manager.pipes:
            self._draw_pipe_pair(surface, pipe)

        # 5. Scrolling ground
        self._blit_wrapped(surface, self._ground_tile, scroll % self.world_width, self.ground_y)

        # 6. Particles
        if self.visual_effects:
            self._draw_particles(surface)

        # 7. Bird
        if show_bird:
            self._draw_bird(surface, env.bird)

    def render_from_state_dict(
        self,
        surface: pygame.Surface,
        state: dict,
    ) -> None:
        """Render a thread-safe FlappyEnvironment snapshot dictionary onto surface."""
        bird_data = state.get("bird", {})
        scroll = float(state.get("steps", 0)) * 4.16  # Approximate world scroll from steps

        surface.blit(self._sky_surface, (0, 0))
        far_cloud_x = (scroll * 0.08) % self.world_width
        near_cloud_x = (scroll * 0.16) % self.world_width
        self._blit_wrapped(surface, self._far_clouds, far_cloud_x, 26)
        self._blit_wrapped(surface, self._near_clouds, near_cloud_x, 72)
        self._blit_wrapped(surface, self._far_hills, (scroll * 0.18) % self.world_width, self.ground_y - 185)
        self._blit_wrapped(surface, self._mid_hills, (scroll * 0.34) % self.world_width, self.ground_y - 140)
        self._blit_wrapped(surface, self._near_hills, (scroll * 0.55) % self.world_width, self.ground_y - 100)

        for p in state.get("pipes", ()):
            pair = PipePair(
                pipe_id=int(p["id"]),
                x=float(p["x"]),
                width=float(p["width"]),
                gap_center=float(p["gap_center"]),
                gap_size=float(p["gap_size"]),
                passed=bool(p.get("passed", False)),
                scored=bool(p.get("scored", False)),
            )
            self._draw_pipe_pair(surface, pair)

        self._blit_wrapped(surface, self._ground_tile, scroll % self.world_width, self.ground_y)

        # Draw peer birds in flock (semi-transparent) before drawing the highlighted leader
        for fx, fy, frot, frad in state.get("flock", ()):
            peer_bird = Bird(
                x=float(fx),
                y=float(fy),
                radius=float(frad),
                start_y=310.0,
                rotation=float(frot),
                alive=True,
                wing_phase=(float(state.get("steps", 0)) * 0.25) % (2.0 * math.pi),
            )
            self._draw_bird(surface, peer_bird, alpha=125)

        if bird_data:
            preview_bird = Bird(
                x=float(bird_data.get("x", 320.0)),
                y=float(bird_data.get("y", 310.0)),
                radius=float(bird_data.get("radius", 16.0)),
                start_y=310.0,
                vy=float(bird_data.get("vy", 0.0)),
                rotation=float(bird_data.get("rotation", 0.0)),
                alive=bool(state.get("alive", True)),
                wing_phase=(float(state.get("steps", 0)) * 0.25) % (2.0 * math.pi),
            )
            self._draw_bird(surface, preview_bird)

    @staticmethod
    def _blit_wrapped(
        surface: pygame.Surface,
        tile: pygame.Surface,
        offset_x: float,
        y: int,
    ) -> None:
        ix = -int(offset_x)
        w = tile.get_width()
        surface.blit(tile, (ix, y))
        if ix < 0:
            surface.blit(tile, (ix + w, y))

    def _draw_pipe_pair(self, surface: pygame.Surface, pipe: PipePair) -> None:
        px = int(round(pipe.x))
        pw = int(round(pipe.width))
        cap_h = 26
        cap_overhang = 5

        # Upper pipe
        top_h = int(round(pipe.top_y))
        if top_h > 0:
            body_h = max(0, top_h - cap_h)
            if body_h > 0:
                surface.blit(
                    self._pipe_body_full,
                    (px, 0),
                    area=pygame.Rect(0, 0, pw, body_h),
                )
                pygame.draw.rect(surface, THEME.PIPE_OUTLINE, pygame.Rect(px, 0, pw, body_h), 2)

            cap_y = top_h - cap_h
            cap_rect = pygame.Rect(px - cap_overhang, cap_y, pw + cap_overhang * 2, cap_h)
            surface.blit(self._pipe_cap_full, cap_rect.topleft)
            pygame.draw.rect(surface, THEME.PIPE_OUTLINE, cap_rect, 2, border_radius=4)
            # Subtle rim shadow underneath upper cap
            pygame.draw.line(
                surface,
                THEME.PIPE_HIGHLIGHT,
                (cap_rect.left + 4, cap_rect.bottom - 4),
                (cap_rect.right - 4, cap_rect.bottom - 4),
                2,
            )

        # Lower pipe
        bot_y = int(round(pipe.bottom_y))
        bot_h = max(0, self.ground_y - bot_y)
        if bot_h > 0:
            body_y = bot_y + cap_h
            body_h = max(0, self.ground_y - body_y)
            if body_h > 0:
                surface.blit(
                    self._pipe_body_full,
                    (px, body_y),
                    area=pygame.Rect(0, 0, pw, body_h),
                )
                pygame.draw.rect(surface, THEME.PIPE_OUTLINE, pygame.Rect(px, body_y, pw, body_h), 2)

            cap_h_actual = min(cap_h, bot_h)
            cap_rect = pygame.Rect(px - cap_overhang, bot_y, pw + cap_overhang * 2, cap_h_actual)
            surface.blit(
                self._pipe_cap_full,
                cap_rect.topleft,
                area=pygame.Rect(0, 0, cap_rect.width, cap_h_actual),
            )
            pygame.draw.rect(surface, THEME.PIPE_OUTLINE, cap_rect, 2, border_radius=4)
            pygame.draw.line(
                surface,
                THEME.PIPE_HIGHLIGHT,
                (cap_rect.left + 4, cap_rect.top + 3),
                (cap_rect.right - 4, cap_rect.top + 3),
                2,
            )

    def _draw_particles(self, surface: pygame.Surface) -> None:
        scratch = self._particle_scratch
        for p in self._particles:
            if not p.active:
                continue
            alpha = int(220 * max(0.0, p.life / p.max_life))
            r = max(1, min(10, int(p.size * (p.life / p.max_life + 0.3))))
            scratch.fill((0, 0, 0, 0))
            pygame.draw.circle(scratch, (*p.color, alpha), (12, 12), r)
            surface.blit(
                scratch,
                (int(p.x - 12), int(p.y - 12)),
            )

    def _draw_bird(self, surface: pygame.Surface, bird: Bird, alpha: int = 255) -> None:
        """Render the original Aether Finch character aligned around bird.radius."""
        canvas = self._bird_canvas
        canvas.fill((0, 0, 0, 0))
        cx, cy = 44, 44
        r = max(12, int(round(bird.radius)))

        # Tail feathers (cobalt-violet accent)
        tail_pts = [
            (cx - r + 2, cy - 3),
            (cx - r - 12, cy - 8),
            (cx - r - 8, cy),
            (cx - r - 13, cy + 6),
            (cx - r + 2, cy + 5),
        ]
        pygame.draw.polygon(canvas, (30, 88, 152), tail_pts)
        pygame.draw.polygon(canvas, (18, 42, 78), tail_pts, 2)

        # Crest feather
        crest_pts = [
            (cx - 2, cy - r + 1),
            (cx - 10, cy - r - 7),
            (cx + 4, cy - r + 2),
        ]
        pygame.draw.polygon(canvas, (34, 211, 238), crest_pts)

        # Main streamlined body (warm amber-gold with shaded underside & cream belly)
        body_rect = pygame.Rect(cx - r - 2, cy - r + 1, r * 2 + 4, r * 2 - 2)
        pygame.draw.ellipse(canvas, (245, 158, 11), body_rect)
        # Belly highlight
        belly_rect = pygame.Rect(cx - r + 4, cy + 1, r * 2 - 8, r - 2)
        pygame.draw.ellipse(canvas, (254, 240, 198), belly_rect)
        # Top sheen
        sheen_rect = pygame.Rect(cx - r + 5, cy - r + 3, r + 4, r // 2 + 2)
        pygame.draw.ellipse(canvas, (253, 210, 96), sheen_rect)
        # Crisp body outline
        pygame.draw.ellipse(canvas, (44, 30, 26), body_rect, 2)

        # Dual-tone sleek beak
        upper_beak = [(cx + r - 2, cy - 4), (cx + r + 13, cy), (cx + r - 2, cy + 2)]
        lower_beak = [(cx + r - 2, cy + 2), (cx + r + 9, cy + 3), (cx + r - 2, cy + 6)]
        pygame.draw.polygon(canvas, (251, 146, 60), upper_beak)
        pygame.draw.polygon(canvas, (217, 70, 39), lower_beak)
        pygame.draw.polygon(canvas, (52, 26, 20), upper_beak, 1)

        # Expressive eye with specular glint
        eye_pos = (cx + int(r * 0.42), cy - int(r * 0.25))
        pygame.draw.circle(canvas, (255, 255, 255), eye_pos, 6)
        pygame.draw.circle(canvas, (28, 32, 48), (eye_pos[0] + 1, eye_pos[1]), 3)
        pygame.draw.circle(canvas, (255, 255, 255), (eye_pos[0] + 2, eye_pos[1] - 1), 1)
        pygame.draw.circle(canvas, (44, 30, 26), eye_pos, 6, 1)

        # Animated procedural wing
        flap_offset = math.sin(bird.wing_phase) * 7.5
        wing_pts = [
            (cx - 6, cy - 1),
            (cx + 4, cy - 2),
            (cx - 2, cy + int(7 + flap_offset)),
            (cx - 14, cy + int(5 + flap_offset * 0.85)),
        ]
        pygame.draw.polygon(canvas, (56, 189, 248), wing_pts)
        pygame.draw.polygon(canvas, (14, 116, 144), wing_pts, 2)

        # Rotate around center (-rotation because pygame rotates CCW for positive angles)
        rotated = pygame.transform.rotozoom(canvas, -bird.rotation, 1.0)
        if alpha < 255:
            rotated.set_alpha(alpha)
        rect = rotated.get_rect(center=(int(round(bird.x)), int(round(bird.y))))
        surface.blit(rotated, rect.topleft)
