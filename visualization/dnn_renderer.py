"""High-performance interactive renderer for Deep Neural Networks (100s neurons, 1000s edges)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pygame

from dnn.architecture import ArchitectureSummary
from dnn.model import DeepNeuralNetwork, ForwardTrace
from ui.typography import Typography
from visualization.camera import Camera2D
from visualization.dnn_stepper import ComputationStepper
from visualization.visualization_theme import VIZ_THEME


@dataclass(frozen=True)
class DeepNetworkLayout:
    """Cached deterministic column layout for a multi-layer dense network."""

    dimensions: tuple[int, ...]
    layer_x: tuple[float, ...]
    positions: np.ndarray  # shape: (total_neurons, 2) world coords indexed by global neuron ID
    layer_slices: tuple[tuple[int, int], ...]  # (start_gid, end_gid_excl) per full layer
    bounds: pygame.Rect
    node_radii: tuple[float, ...]  # radius per full layer index


class DeepNetworkCanvasRenderer:
    """Renders multi-layer DNN topology, cached edges, signals, and interactive highlights."""

    def __init__(self) -> None:
        self._cached_dims: tuple[int, ...] | None = None
        self._cached_layout: DeepNetworkLayout | None = None

        # Offscreen viewport edge cache: invalidated only when camera moves, model changes, or zoom shifts
        self._edge_cache_surface: pygame.Surface | None = None
        self._edge_cache_key: tuple | None = None

        self._glow_cache: dict[tuple[tuple[int, int, int], int], pygame.Surface] = {}
        self._grid_phase: float = 0.0
        self._pulse_phase: float = 0.0

        self.show_weights: bool = True
        self.show_signals: bool = True
        self.show_labels: bool = True
        self.detail_level: str = "HIGH"  # "LOW", "MED", "HIGH"

        self.hovered_neuron_id: int | None = None
        self.selected_neuron_id: int | None = None
        self.selected_connection: tuple[int, int] | None = None  # (src_gid, dst_gid)
        self.hovered_connection: tuple[int, int] | None = None

    def get_layout(self, summary: ArchitectureSummary) -> DeepNetworkLayout:
        dims = summary.dimensions
        if self._cached_dims == dims and self._cached_layout is not None:
            return self._cached_layout

        num_layers = len(dims)
        max_dim = max(dims)
        x_gap = max(210.0, min(320.0, 260.0 + num_layers * 6.0))
        total_w = (num_layers - 1) * x_gap

        layer_xs: list[float] = []
        positions_list: list[tuple[float, float]] = []
        slices: list[tuple[int, int]] = []
        radii: list[float] = []

        cursor = 0
        for l_idx, d in enumerate(dims):
            lx = -total_w * 0.5 + l_idx * x_gap
            layer_xs.append(lx)
            # Adaptive spacing keeps 64-neuron columns sleek while small layers remain airy
            if d <= 8:
                y_gap = 64.0
                r = 17.0
            elif d <= 20:
                y_gap = 38.0
                r = 12.5
            elif d <= 40:
                y_gap = 25.0
                r = 9.0
            else:
                y_gap = 18.0
                r = 6.8
            if l_idx == 0 or l_idx == num_layers - 1:
                r = max(r, 15.0 if d <= 12 else 11.0)
            radii.append(r)

            col_h = (d - 1) * y_gap
            start_y = -col_h * 0.5
            for i in range(d):
                positions_list.append((lx, start_y + i * y_gap))
            slices.append((cursor, cursor + d))
            cursor += d

        pos_arr = np.asarray(positions_list, dtype=np.float64)
        min_x = float(np.min(pos_arr[:, 0])) - 90.0
        max_x = float(np.max(pos_arr[:, 0])) + 90.0
        min_y = float(np.min(pos_arr[:, 1])) - 70.0
        max_y = float(np.max(pos_arr[:, 1])) + 70.0
        bounds = pygame.Rect(int(min_x), int(min_y), int(max_x - min_x), int(max_y - min_y))

        layout = DeepNetworkLayout(
            dimensions=dims,
            layer_x=tuple(layer_xs),
            positions=pos_arr,
            layer_slices=tuple(slices),
            bounds=bounds,
            node_radii=tuple(radii),
        )
        self._cached_dims = dims
        self._cached_layout = layout
        self._edge_cache_key = None
        return layout

    def invalidate_edge_cache(self) -> None:
        self._edge_cache_key = None

    def update(self, dt: float, playing: bool) -> None:
        self._grid_phase = (self._grid_phase + dt * 8.0) % 40.0
        if self.show_signals:
            rate = 1.6 if playing else 0.75
            self._pulse_phase = (self._pulse_phase + dt * rate) % 1.0

    def _get_glow_sprite(self, color: tuple[int, int, int], radius_px: int) -> pygame.Surface:
        rb = max(10, int(round(radius_px / 3.0) * 3))
        key = (color, rb)
        cached = self._glow_cache.get(key)
        if cached is not None:
            return cached
        sz = rb * 2 + 4
        surf = pygame.Surface((sz, sz), pygame.SRCALPHA)
        ctr = (sz // 2, sz // 2)
        for i, frac in enumerate((1.0, 0.72, 0.48)):
            pygame.draw.circle(surf, (*color, 26 + i * 20), ctr, max(3, int(rb * frac)))
        self._glow_cache[key] = surf
        return surf

    def hit_test_neuron(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        layout: DeepNetworkLayout,
    ) -> int | None:
        if not viewport_rect.collidepoint(mouse_pos):
            return None
        wx, wy = camera.screen_to_world(mouse_pos, viewport_rect)
        # Check which layer x-column is within click range first (fast O(L))
        for l_idx, lx in enumerate(layout.layer_x):
            r_world = layout.node_radii[l_idx] + max(6.0, 7.0 / max(0.3, camera.zoom))
            if abs(wx - lx) <= r_world:
                s, e = layout.layer_slices[l_idx]
                ys = layout.positions[s:e, 1]
                dists = np.abs(ys - wy)
                best_local = int(np.argmin(dists))
                if dists[best_local] <= r_world:
                    return s + best_local
        return None

    def hit_test_connection(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
    ) -> tuple[int, int] | None:
        """Vectorized NumPy hit-test across real connections between adjacent columns."""
        if not viewport_rect.collidepoint(mouse_pos):
            return None
        wx, wy = camera.screen_to_world(mouse_pos, viewport_rect)
        tol_world = 8.0 / max(0.3, camera.zoom)

        # Find which adjacent layer pair spans wx
        for l_idx in range(len(model.layers)):
            x1 = layout.layer_x[l_idx]
            x2 = layout.layer_x[l_idx + 1]
            if not (x1 - tol_world <= wx <= x2 + tol_world):
                continue

            s_src, e_src = layout.layer_slices[l_idx]
            s_dst, e_dst = layout.layer_slices[l_idx + 1]
            src_y = layout.positions[s_src:e_src, 1]  # (in_d,)
            dst_y = layout.positions[s_dst:e_dst, 1]  # (out_d,)

            dx = x2 - x1
            t = max(0.0, min(1.0, (wx - x1) / max(1e-6, dx)))
            # Compute y along every straight segment (out_d, in_d) at normalized horizontal t
            # proj_y = (1 - t) * src_y[None, :] + t * dst_y[:, None]
            proj_y = (1.0 - t) * src_y[np.newaxis, :] + t * dst_y[:, np.newaxis]
            # Exact perpendicular distance factor cos(theta) = dx / sqrt(dx^2 + dy^2)
            dy_mat = dst_y[:, np.newaxis] - src_y[np.newaxis, :]
            cos_theta = dx / np.sqrt(dx * dx + dy_mat * dy_mat)
            perp_dist = np.abs(wy - proj_y) * cos_theta
            min_flat = int(np.argmin(perp_dist))
            out_local, in_local = divmod(min_flat, len(src_y))
            if float(perp_dist[out_local, in_local]) <= tol_world:
                return (s_src + int(in_local), s_dst + int(out_local))
        return None

    def handle_click(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
    ) -> bool:
        nid = self.hit_test_neuron(mouse_pos, viewport_rect, camera, layout)
        if nid is not None:
            self.selected_neuron_id = nid
            self.selected_connection = None
            return True
        conn = self.hit_test_connection(mouse_pos, viewport_rect, camera, model, layout)
        if conn is not None:
            self.selected_connection = conn
            self.selected_neuron_id = None
            return True
        return False

    def _ensure_edge_cache(
        self,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
        epoch_step_token: int,
    ) -> pygame.Surface:
        key = (
            viewport_rect.size,
            round(camera.x, 2),
            round(camera.y, 2),
            round(camera.zoom, 3),
            layout.dimensions,
            epoch_step_token,
            self.show_weights,
            self.detail_level,
        )
        if self._edge_cache_surface is not None and self._edge_cache_key == key:
            return self._edge_cache_surface

        surf = pygame.Surface(viewport_rect.size, pygame.SRCALPHA)
        pos = layout.positions
        sx_all = (viewport_rect.width * 0.5) + (pos[:, 0] - camera.x) * camera.zoom
        sy_all = (viewport_rect.height * 0.5) + (pos[:, 1] - camera.y) * camera.zoom

        total_conns = model.summarize().total_connections
        # Adaptive base alpha so dense 10k-edge webs read as clean structured bundles without whiteout
        if total_conns > 4000:
            base_alpha = 32 if self.detail_level != "LOW" else 22
        elif total_conns > 800:
            base_alpha = 64
        else:
            base_alpha = 135

        w_cap = 1.5
        for l_idx, layer in enumerate(model.layers):
            s_src, e_src = layout.layer_slices[l_idx]
            s_dst, e_dst = layout.layer_slices[l_idx + 1]
            x1 = int(round(sx_all[s_src]))
            x2 = int(round(sx_all[s_dst]))
            if x2 < -10 or x1 > viewport_rect.width + 10:
                continue

            W = layer.W
            src_ys = sy_all[s_src:e_src]
            dst_ys = sy_all[s_dst:e_dst]
            max_abs_w = max(0.25, float(np.max(np.abs(W)))) if W.size else 1.0
            w_scale = min(w_cap, max_abs_w)

            for o_i in range(layer.out_dim):
                y2 = int(round(dst_ys[o_i]))
                if y2 < -40 or y2 > viewport_rect.height + 40:
                    continue
                row = W[o_i]
                for i_j in range(layer.in_dim):
                    y1 = int(round(src_ys[i_j]))
                    if (y1 < -40 and y2 < -40) or (y1 > viewport_rect.height + 40 and y2 > viewport_rect.height + 40):
                        continue
                    w = float(row[i_j])
                    mag = min(1.0, abs(w) / max(1e-6, w_scale))
                    if not self.show_weights or abs(w) < 0.015:
                        col = (*VIZ_THEME.NEUTRAL_SLATE, max(12, base_alpha // 2))
                        width = 1
                    elif w > 0.0:
                        a = min(230, int(base_alpha + mag * 90))
                        col = (*VIZ_THEME.POS_CYAN, a)
                        width = 2 if (total_conns <= 600 and mag > 0.55) else 1
                    else:
                        a = min(230, int(base_alpha + mag * 90))
                        col = (*VIZ_THEME.NEG_PINK, a)
                        width = 2 if (total_conns <= 600 and mag > 0.55) else 1

                    pygame.draw.line(surf, col, (x1, y1), (x2, y2), width)

        self._edge_cache_surface = surf
        self._edge_cache_key = key
        return surf

    def render(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        trace: ForwardTrace | None,
        stepper: ComputationStepper,
        typo: Typography,
        mouse_pos: tuple[int, int],
        epoch_step_token: int,
    ) -> None:
        prev_clip = surface.get_clip()
        surface.set_clip(viewport_rect)

        pygame.draw.rect(surface, VIZ_THEME.CANVAS_BG, viewport_rect)
        self._draw_grid(surface, viewport_rect, camera)

        summary = model.summarize()
        layout = self.get_layout(summary)

        # 1. Blit cached real weight connections
        edge_surf = self._ensure_edge_cache(viewport_rect, camera, model, layout, epoch_step_token)
        surface.blit(edge_surf, viewport_rect.topleft)

        # 2. Highlight active computation / hovered / selected connections & directional pulses
        self._draw_highlighted_connections_and_signals(
            surface, viewport_rect, camera, model, layout, trace, stepper
        )

        # 3. Render neurons & layer column headers
        self._draw_neurons_and_headers(
            surface, viewport_rect, camera, model, layout, trace, stepper, typo
        )

        # 4. Hover tooltip
        if viewport_rect.collidepoint(mouse_pos):
            self.draw_tooltip_if_any(surface, viewport_rect, model, trace, stepper, typo, mouse_pos)

        surface.set_clip(prev_clip)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BORDER, viewport_rect, 1, border_radius=10)

    def _draw_grid(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
    ) -> None:
        step = max(20.0, 40.0 * camera.zoom)
        ox = (viewport_rect.centerx - camera.x * camera.zoom + self._grid_phase * 0.25) % step
        oy = (viewport_rect.centery - camera.y * camera.zoom) % step
        x = viewport_rect.left + ox
        idx = 0
        while x < viewport_rect.right:
            col = VIZ_THEME.GRID_MAJOR if idx % 4 == 0 else VIZ_THEME.GRID_MINOR
            pygame.draw.line(surface, col, (int(x), viewport_rect.top), (int(x), viewport_rect.bottom), 1)
            x += step
            idx += 1
        y = viewport_rect.top + oy
        idx = 0
        while y < viewport_rect.bottom:
            col = VIZ_THEME.GRID_MAJOR if idx % 4 == 0 else VIZ_THEME.GRID_MINOR
            pygame.draw.line(surface, col, (viewport_rect.left, int(y)), (viewport_rect.right, int(y)), 1)
            y += step
            idx += 1

    def _draw_highlighted_connections_and_signals(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
        trace: ForwardTrace | None,
        stepper: ComputationStepper,
    ) -> None:
        pos = layout.positions

        def w2s(gid: int) -> tuple[int, int]:
            sx, sy = camera.world_to_screen((float(pos[gid, 0]), float(pos[gid, 1])), viewport_rect)
            return int(round(sx)), int(round(sy))

        # Directional real computational pulses along active or completed layer pairs
        if (
            self.show_signals
            and trace is not None
            and stepper.trace_matches_dimensions(layout.dimensions)
        ):
            active_dense_idx: int | None = None
            st = stepper.active_stage
            if st is not None and st.dense_layer_index is not None:
                active_dense_idx = st.dense_layer_index

            layer_indices = (
                [active_dense_idx]
                if (stepper.playing and active_dense_idx is not None and active_dense_idx < len(model.layers))
                else list(range(len(model.layers)))
            )
            for l_idx in layer_indices:
                if not stepper.is_layer_activated(l_idx):
                    continue
                layer = model.layers[l_idx]
                prev_a = trace.input_values if l_idx == 0 else trace.layer_traces[l_idx - 1].activations
                if prev_a.shape[0] != layer.in_dim:
                    continue
                # Top weighted contributions |w_ji * a_i| in this layer keep dense webs crisp
                contrib = np.abs(layer.W * prev_a[np.newaxis, :])
                flat_k = min(36, contrib.size)
                if flat_k <= 0:
                    continue
                top_flat = np.argpartition(contrib.ravel(), -flat_k)[-flat_k:]
                s_src, _ = layout.layer_slices[l_idx]
                s_dst, _ = layout.layer_slices[l_idx + 1]
                for flat_idx in top_flat:
                    o_i, i_j = divmod(int(flat_idx), layer.in_dim)
                    signed_c = float(layer.W[o_i, i_j] * prev_a[i_j])
                    if abs(signed_c) < 1e-4:
                        continue
                    p1 = w2s(s_src + i_j)
                    p2 = w2s(s_dst + o_i)
                    col = VIZ_THEME.POS_CYAN if signed_c >= 0.0 else VIZ_THEME.NEG_PINK
                    if stepper.is_layer_summing(l_idx):
                        pygame.draw.line(surface, col, p1, p2, 1)
                    t = (self._pulse_phase + ((i_j * 7 + o_i * 13) % 10) * 0.1) % 1.0
                    if stepper.backprop_mode:
                        t = 1.0 - t  # Backward propagation indicator direction
                    px = int(round(p1[0] + (p2[0] - p1[0]) * t))
                    py = int(round(p1[1] + (p2[1] - p1[1]) * t))
                    pygame.draw.circle(surface, col, (px, py), 3)

        # Highlight incoming & outgoing edges for selected neuron
        if self.selected_neuron_id is not None and 0 <= self.selected_neuron_id < model.total_neurons:
            l_idx, local_i = model.locate_neuron(self.selected_neuron_id)
            p_sel = w2s(self.selected_neuron_id)

            if l_idx > 0:
                layer = model.layers[l_idx - 1]
                s_src, _ = layout.layer_slices[l_idx - 1]
                row = layer.W[local_i]
                for j in range(layer.in_dim):
                    w = float(row[j])
                    col = VIZ_THEME.POS_CYAN if w >= 0 else VIZ_THEME.NEG_PINK
                    p_src = w2s(s_src + j)
                    pygame.draw.line(surface, col, p_src, p_sel, 2 if abs(w) > 0.2 else 1)

            if l_idx < len(model.layers):
                layer = model.layers[l_idx]
                s_dst, _ = layout.layer_slices[l_idx + 1]
                col_vec = layer.W[:, local_i]
                for k in range(layer.out_dim):
                    w = float(col_vec[k])
                    col = VIZ_THEME.POS_CYAN if w >= 0 else VIZ_THEME.NEG_PINK
                    p_dst = w2s(s_dst + k)
                    pygame.draw.line(surface, col, p_sel, p_dst, 2 if abs(w) > 0.2 else 1)

        # Selected or hovered individual connection
        for edge, is_sel in ((self.hovered_connection, False), (self.selected_connection, True)):
            if edge is None:
                continue
            src_gid, dst_gid = edge
            if src_gid < model.total_neurons and dst_gid < model.total_neurons:
                p1, p2 = w2s(src_gid), w2s(dst_gid)
                pygame.draw.line(
                    surface,
                    VIZ_THEME.SELECTION_GOLD if is_sel else (255, 255, 255),
                    p1,
                    p2,
                    4 if is_sel else 3,
                )

    def _draw_neurons_and_headers(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
        trace: ForwardTrace | None,
        stepper: ComputationStepper,
        typo: Typography,
    ) -> None:
        pos = layout.positions
        dims = layout.dimensions
        num_layers = len(dims)
        glow_budget_allowed = self.detail_level == "HIGH"

        for l_idx, (s, e) in enumerate(layout.layer_slices):
            role = "input" if l_idx == 0 else ("output" if l_idx == num_layers - 1 else "hidden")
            vals = stepper.neuron_values_for_full_layer(l_idx)
            if vals is not None and len(vals) != (e - s):
                vals = None
            r_px = max(3, int(round(layout.node_radii[l_idx] * camera.zoom)))
            val_scale = max(1.0, float(np.max(np.abs(vals)))) if (vals is not None and vals.size) else 1.0

            # Layer column header
            hx, hy = camera.world_to_screen((layout.layer_x[l_idx], float(layout.bounds.top + 18)), viewport_rect)
            if viewport_rect.left - 80 <= hx <= viewport_rect.right + 80:
                if l_idx == 0:
                    hdr = f"IN ({dims[0]})"
                    hcol = VIZ_THEME.POS_CYAN
                elif l_idx == num_layers - 1:
                    act = model.layers[-1].activation_name.upper()
                    hdr = f"OUT ({dims[-1]}) {act}"
                    hcol = VIZ_THEME.VIOLET_BRIGHT
                else:
                    act = model.layers[l_idx - 1].activation_name.upper()
                    hdr = f"H{l_idx} ({dims[l_idx]}) {act}"
                    hcol = VIZ_THEME.TEXT_SECONDARY
                typo.draw_text(
                    surface,
                    hdr,
                    (int(hx), max(viewport_rect.top + 10, int(hy))),
                    size=10,
                    color=hcol,
                    bold=True,
                    mono=True,
                    align="center",
                )

            for local_i, gid in enumerate(range(s, e)):
                sx, sy = camera.world_to_screen((float(pos[gid, 0]), float(pos[gid, 1])), viewport_rect)
                if not (
                    viewport_rect.left - 30 <= sx <= viewport_rect.right + 30
                    and viewport_rect.top - 30 <= sy <= viewport_rect.bottom + 30
                ):
                    continue
                ix, iy = int(round(sx)), int(round(sy))
                val = float(vals[local_i]) if vals is not None else None

                if role == "input":
                    base_bg, base_ring = VIZ_THEME.INPUT_BASE, VIZ_THEME.POS_CYAN
                elif role == "output":
                    base_bg, base_ring = VIZ_THEME.OUTPUT_BASE, VIZ_THEME.VIOLET_BRIGHT
                else:
                    base_bg, base_ring = VIZ_THEME.HIDDEN_BASE, VIZ_THEME.VIOLET_ACCENT

                is_sel = gid == self.selected_neuron_id
                is_hov = gid == self.hovered_neuron_id
                if val is None:
                    fill, ring = base_bg, VIZ_THEME.PANEL_BORDER
                    mag = 0.0
                else:
                    mag = max(0.0, min(1.0, abs(val) / val_scale))
                    accent = VIZ_THEME.POS_CYAN if val >= 0.0 else VIZ_THEME.NEG_PINK
                    fill = tuple(int(base_bg[c] + (accent[c] - base_bg[c]) * (0.65 * mag)) for c in range(3))
                    ring = tuple(int(base_ring[c] + (accent[c] - base_ring[c]) * mag) for c in range(3))

                    # Subtle glow only for active, zoomed, or highlighted neurons to preserve 60 FPS
                    if glow_budget_allowed and (is_sel or is_hov or (mag > 0.45 and (dims[l_idx] <= 32 or r_px >= 9))):
                        glow_s = self._get_glow_sprite(accent, r_px + 7)
                        surface.blit(glow_s, glow_s.get_rect(center=(ix, iy)))

                if is_sel:
                    ring = VIZ_THEME.SELECTION_GOLD
                elif is_hov:
                    ring = (255, 255, 255)

                pygame.draw.circle(surface, fill, (ix, iy), r_px)
                pygame.draw.circle(surface, ring, (ix, iy), r_px, 2 if (is_sel or is_hov or r_px >= 9) else 1)

                if self.show_labels and r_px >= 12:
                    lbl = f"{val:+.2f}" if (val is not None and r_px >= 15) else str(gid)
                    typo.draw_text(
                        surface,
                        lbl,
                        (ix, iy),
                        size=9 if r_px < 15 else 10,
                        color=VIZ_THEME.TEXT_PRIMARY,
                        mono=True,
                        align="center",
                    )

    def update_hover(
        self,
        mouse_pos: tuple[int, int],
        viewport_rect: pygame.Rect,
        camera: Camera2D,
        model: DeepNeuralNetwork,
        layout: DeepNetworkLayout,
    ) -> None:
        self.hovered_neuron_id = self.hit_test_neuron(mouse_pos, viewport_rect, camera, layout)
        if self.hovered_neuron_id is not None:
            self.hovered_connection = None
        else:
            # Only hit-test connections on hover when network <= 1500 edges (or click handles all sizes!)
            if model.summarize().total_connections <= 1500:
                self.hovered_connection = self.hit_test_connection(mouse_pos, viewport_rect, camera, model, layout)
            else:
                self.hovered_connection = None

    def draw_tooltip_if_any(
        self,
        surface: pygame.Surface,
        viewport_rect: pygame.Rect,
        model: DeepNeuralNetwork,
        trace: ForwardTrace | None,
        stepper: ComputationStepper,
        typo: Typography,
        mouse_pos: tuple[int, int],
    ) -> None:
        if not viewport_rect.collidepoint(mouse_pos):
            return
        text: str | None = None
        if self.hovered_neuron_id is not None and 0 <= self.hovered_neuron_id < model.total_neurons:
            l_idx, local_i = model.locate_neuron(self.hovered_neuron_id)
            vals = stepper.neuron_values_for_full_layer(l_idx)
            v_str = (
                f"{vals[local_i]:+.4f}"
                if (vals is not None and local_i < len(vals))
                else "PENDING"
            )
            role = "Input" if l_idx == 0 else ("Output" if l_idx == len(model.layers) else f"H{l_idx}")
            text = f"Neuron #{self.hovered_neuron_id} ({role}[{local_i}]) | a={v_str}"
        elif self.hovered_connection is not None:
            src_gid, dst_gid = self.hovered_connection
            if (
                0 <= src_gid < model.total_neurons
                and 0 <= dst_gid < model.total_neurons
            ):
                s_l, s_i = model.locate_neuron(src_gid)
                d_l, d_i = model.locate_neuron(dst_gid)
                if d_l == s_l + 1 and s_l < len(model.layers):
                    dense = model.layers[s_l]
                    if d_i < dense.out_dim and s_i < dense.in_dim:
                        w = float(dense.W[d_i, s_i])
                        text = f"Edge #{src_gid} -> #{dst_gid} | w={w:+.4f}"

        if not text:
            return
        font = typo.get_font(11, mono=True)
        surf = font.render(text, True, VIZ_THEME.TEXT_PRIMARY)
        box = surf.get_rect()
        box.topleft = (
            min(viewport_rect.right - box.width - 14, mouse_pos[0] + 14),
            max(viewport_rect.top + 8, mouse_pos[1] - 24),
        )
        bg = box.inflate(12, 8)
        pygame.draw.rect(surface, VIZ_THEME.PANEL_BG, bg, border_radius=6)
        pygame.draw.rect(surface, VIZ_THEME.POS_CYAN, bg, 1, border_radius=6)
        surface.blit(surf, box)
