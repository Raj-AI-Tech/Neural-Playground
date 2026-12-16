"""Audio manager with graceful fallback when mixer or audio assets are unavailable."""

from __future__ import annotations

from pathlib import Path
import pygame


class AudioManager:
    """Manages sound effects and background music with volume controls and safe fallbacks."""

    SOUND_FILES = {
        "jump": "jump.wav",
        "score": "score.wav",
        "collision": "collision.wav",
        "game_over": "game_over.wav",
    }
    MUSIC_FILE = "ambient_loop.wav"

    def __init__(
        self,
        assets_dir: str | Path | None = None,
        master_volume: float = 0.8,
        sfx_volume: float = 0.85,
        music_enabled: bool = True,
    ) -> None:
        if assets_dir is None:
            assets_dir = Path(__file__).resolve().parent.parent / "assets" / "audio"
        self.assets_dir = Path(assets_dir)

        self.master_volume = max(0.0, min(1.0, float(master_volume)))
        self.sfx_volume = max(0.0, min(1.0, float(sfx_volume)))
        self.music_enabled = bool(music_enabled)

        self._mixer_available = False
        self._sounds: dict[str, pygame.mixer.Sound] = {}
        self._music_loaded = False
        self._music_playing = False

        self._initialize_mixer()
        if self._mixer_available:
            self._load_assets()
            self._apply_volumes()

    def _initialize_mixer(self) -> None:
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            self._mixer_available = pygame.mixer.get_init() is not None
        except pygame.error:
            self._mixer_available = False

    def _load_assets(self) -> None:
        for key, filename in self.SOUND_FILES.items():
            path = self.assets_dir / filename
            if path.exists():
                try:
                    self._sounds[key] = pygame.mixer.Sound(str(path))
                except pygame.error:
                    pass

        music_path = self.assets_dir / self.MUSIC_FILE
        if music_path.exists():
            try:
                pygame.mixer.music.load(str(music_path))
                self._music_loaded = True
            except pygame.error:
                self._music_loaded = False

    def configure(
        self,
        master_volume: float | None = None,
        sfx_volume: float | None = None,
        music_enabled: bool | None = None,
    ) -> None:
        """Update volume and music state dynamically."""
        if master_volume is not None:
            self.master_volume = max(0.0, min(1.0, float(master_volume)))
        if sfx_volume is not None:
            self.sfx_volume = max(0.0, min(1.0, float(sfx_volume)))
        if music_enabled is not None:
            self.music_enabled = bool(music_enabled)

        self._apply_volumes()
        if self.music_enabled:
            self.start_music()
        else:
            self.stop_music()

    def _apply_volumes(self) -> None:
        if not self._mixer_available:
            return
        effective_sfx = self.master_volume * self.sfx_volume
        for sound in self._sounds.values():
            try:
                sound.set_volume(effective_sfx)
            except pygame.error:
                pass
        try:
            pygame.mixer.music.set_volume(self.master_volume * 0.32)
        except pygame.error:
            pass

    def play_sfx(self, name: str) -> None:
        """Play a named sound effect if mixer and sound asset are available."""
        if not self._mixer_available:
            return
        sound = self._sounds.get(name)
        if sound is None:
            return
        try:
            sound.set_volume(self.master_volume * self.sfx_volume)
            sound.play()
        except pygame.error:
            pass

    def start_music(self) -> None:
        """Start looping ambient background music when enabled and available."""
        if not (self._mixer_available and self._music_loaded and self.music_enabled):
            return
        if self._music_playing:
            return
        try:
            pygame.mixer.music.set_volume(self.master_volume * 0.32)
            pygame.mixer.music.play(loops=-1, fade_ms=600)
            self._music_playing = True
        except pygame.error:
            self._music_playing = False

    def stop_music(self) -> None:
        """Stop background music safely."""
        if not self._mixer_available:
            return
        try:
            pygame.mixer.music.stop()
        except pygame.error:
            pass
        self._music_playing = False

    def shutdown(self) -> None:
        """Release audio resources cleanly."""
        self.stop_music()
        self._sounds.clear()
        if self._mixer_available:
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
            self._mixer_available = False
