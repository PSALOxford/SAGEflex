// Each silent replay advances when the last frame has played.
(() => {
  const gallery = document.querySelector(".sf-replays");
  const slides = [...gallery.querySelectorAll(".sf-study")];
  const videos = slides.map(slide => slide.querySelector("video"));
  const controls = gallery.querySelector(".sf-controls");
  const toggle = controls.querySelector(".sf-playback");
  const fullscreen = controls.querySelector(".sf-fullscreen");
  const selector = controls.querySelector(".sf-selector");
  const choices = selector.querySelectorAll("button");
  const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");
  let current = 0;
  let paused = reducedMotion.matches;
  let inView = false;

  function updatePlayback() {
    const video = videos[current];
    toggle.classList.toggle("paused", paused);
    toggle.setAttribute("aria-label", paused ? "Play" : "Pause");
    if (paused || !inView || document.hidden) {
      video.pause();
      return;
    }
    video.play().catch(error => {
      // Switching examples can interrupt a pending play request.
      if (error.name !== "AbortError" && video === videos[current]) {
        paused = true;
        updatePlayback();
      }
    });
  }

  function select(index) {
    videos[current].pause();
    current = index;
    selector.style.setProperty("--selected", current);
    slides.forEach((slide, i) => {
      slide.inert = i !== current;
      choices[i].setAttribute("aria-pressed", i === current);
    });
    choices[current].style.setProperty("--progress", 0);
    videos[current].currentTime = 0;
    updatePlayback();
  }

  videos.forEach((video, i) => {
    const next = (i + 1) % videos.length;
    video.addEventListener("playing", () => {
      videos[next].preload = "auto";
    });
    video.addEventListener("timeupdate", () => {
      if (video.duration) {
        choices[i].style.setProperty("--progress", video.currentTime / video.duration);
      }
    });
    video.addEventListener("ended", () => {
      if (i === current) select(next);
    });
    choices[i].addEventListener("click", () => select(i));
    choices[i].addEventListener("keydown", event => {
      if (!["ArrowLeft", "ArrowRight"].includes(event.key)) return;
      event.preventDefault();
      select(event.key === "ArrowRight" ? next : (i + videos.length - 1) % videos.length);
      choices[current].focus();
    });
  });

  toggle.addEventListener("click", () => {
    paused = !paused;
    updatePlayback();
  });
  fullscreen.hidden = !document.fullscreenEnabled;
  fullscreen.addEventListener("click", () => {
    if (document.fullscreenElement === gallery) document.exitFullscreen();
    else gallery.requestFullscreen();
  });
  gallery.addEventListener("fullscreenchange", () => {
    const expanded = document.fullscreenElement === gallery;
    fullscreen.setAttribute("aria-label", expanded ? "Exit fullscreen" : "Enter fullscreen");
  });
  gallery.addEventListener("focusin", event => {
    if (event.target.matches("a:focus-visible")) {
      paused = true;
      updatePlayback();
    }
  });
  reducedMotion.addEventListener("change", () => {
    paused = reducedMotion.matches;
    updatePlayback();
  });
  document.addEventListener("visibilitychange", updatePlayback);
  selector.style.setProperty("--count", choices.length);
  select(0);
  controls.hidden = false;

  // On a phone in landscape, the plot can be taller than the screen.
  const threshold = 0.25;
  new IntersectionObserver(([entry]) => {
    inView = entry.intersectionRatio >= threshold;
    updatePlayback();
  }, {threshold}).observe(videos[0]);
})();
