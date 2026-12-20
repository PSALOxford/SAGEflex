// Keep the commands in the document so they also work without JavaScript.
(() => {
  const panel = document.querySelector(".sf-install");
  const recipes = panel.querySelectorAll(".sf-recipe");
  const form = document.createElement("form");
  form.className = "sf-platforms";
  form.setAttribute("aria-label", "Installation options");

  function choices(name, title, options) {
    const group = document.createElement("fieldset");
    const legend = document.createElement("legend");
    legend.textContent = title;
    group.append(legend);
    for (const [value, text] of Object.entries(options)) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = name;
      input.value = value;
      label.append(input, text);
      group.append(label);
    }
    form.append(group);
    return form.elements.namedItem(name);
  }

  const platform = choices("platform", "Compute platform", {
    cpu: "CPU", nvidia: "NVIDIA GPU", amd: "AMD GPU", tpu: "Google TPU",
  });
  const os = choices("os", "Operating system", {
    linux: "Linux", mac: "macOS", windows: "Windows",
  });
  const arch = choices("arch", "CPU architecture", { x86: "x86-64", arm: "ARM64" });
  const cuda = choices("cuda", "NVIDIA software", {
    cuda12: "CUDA 12", cuda13: "CUDA 13", cudss: "CUDA 13 + cuDSS",
  });

  const installer = choices("installer", "Package manager", { uv: "uv", pip: "pip" });

  const copy = document.createElement("button");
  copy.type = "button";
  copy.className = "sf-copy-install";
  copy.setAttribute("aria-live", "polite");
  panel.prepend(form);
  let active;

  function update() {
    const cpu = platform.value === "cpu";
    const nvidia = platform.value === "nvidia";
    for (const input of os) input.disabled = !cpu && input.value !== "linux";
    if (!cpu) os.value = "linux";
    arch[0].disabled = os.value === "mac";
    arch[1].disabled = os.value === "windows" || !(cpu || nvidia);
    if (arch[0].disabled) arch.value = "arm";
    if (arch[1].disabled) arch.value = "x86";
    const arm = arch.value === "arm" && os.value === "linux";
    cuda[0].closest("fieldset").hidden = !nvidia;

    let target = platform.value;
    if (nvidia) target = cuda.value + (arm ? "-arm" : "");
    if (cpu && arm) target = "arm";
    if (os.value !== "linux") target = os.value;
    active = panel.querySelector(".sf-" + target);
    for (const recipe of recipes) recipe.hidden = recipe !== active;
    active.querySelector(".sf-uv").hidden = installer.value !== "uv";
    active.querySelector(".sf-pip").hidden = installer.value !== "pip";
    active.querySelector("p").append(copy);
    copy.textContent = "Copy commands";
  }

  copy.addEventListener("click", async () => {
    const code = active.querySelector(".sf-" + installer.value + " pre");
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      copy.textContent = "Copied";
    } catch {
      window.getSelection().selectAllChildren(code);
      copy.textContent = "Press Ctrl+C or ⌘C";
    }
  });
  platform.value = "cpu";
  os.value = "linux";
  arch.value = "x86";
  cuda.value = "cuda13";
  installer.value = "uv";
  form.addEventListener("change", update);
  update();
})();
