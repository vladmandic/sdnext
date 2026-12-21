const themeToggle = document.querySelector('.theme-toggle');
const colorScheme = window.matchMedia('(prefers-color-scheme: dark)');
const themeStorageKey = 'sdnext-home-theme';
const savedTheme = localStorage.getItem(themeStorageKey);

if (savedTheme === 'dark' || savedTheme === 'light') document.documentElement.dataset.theme = savedTheme;

function currentTheme() {
  return document.documentElement.dataset.theme || (colorScheme.matches ? 'dark' : 'light');
}

function updateThemeToggle() {
  const label = `Switch to ${currentTheme() === 'dark' ? 'light' : 'dark'} theme`;
  themeToggle.setAttribute('aria-label', label);
  themeToggle.title = label;
}

themeToggle.addEventListener('click', () => {
  const nextTheme = currentTheme() === 'dark' ? 'light' : 'dark';
  document.documentElement.dataset.theme = nextTheme;
  localStorage.setItem(themeStorageKey, nextTheme);
  updateThemeToggle();
});

colorScheme.addEventListener('change', () => {
  if (!document.documentElement.dataset.theme) updateThemeToggle();
});

updateThemeToggle();

const menuToggle = document.querySelector('.menu-toggle');
const siteNav = document.querySelector('.site-nav');

function setNavigationOpen(open) {
  menuToggle.setAttribute('aria-expanded', String(open));
  menuToggle.setAttribute('aria-label', `${open ? 'Close' : 'Open'} navigation menu`);
  menuToggle.title = `${open ? 'Close' : 'Open'} navigation menu`;
  siteNav.classList.toggle('is-open', open);
}

menuToggle.addEventListener('click', () => {
  setNavigationOpen(menuToggle.getAttribute('aria-expanded') !== 'true');
});

siteNav.addEventListener('click', (event) => {
  if (event.target.closest('a')) {
    setNavigationOpen(false);
    menuToggle.focus({ preventScroll: true });
  }
});

const quickStartTabs = [...document.querySelectorAll('.quick-start-tab')];

function activateQuickStartTab(activeTab, moveFocus = false) {
  quickStartTabs.forEach((tab) => {
    const active = tab === activeTab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
    document.getElementById(tab.getAttribute('aria-controls')).hidden = !active;
  });
  if (moveFocus) activeTab.focus();
}

quickStartTabs.forEach((tab, index) => {
  tab.addEventListener('click', () => activateQuickStartTab(tab));
  tab.addEventListener('keydown', (event) => {
    let nextIndex;
    if (event.key === 'ArrowRight') nextIndex = (index + 1) % quickStartTabs.length;
    else if (event.key === 'ArrowLeft') nextIndex = (index - 1 + quickStartTabs.length) % quickStartTabs.length;
    else if (event.key === 'Home') nextIndex = 0;
    else if (event.key === 'End') nextIndex = quickStartTabs.length - 1;
    else return;
    event.preventDefault();
    activateQuickStartTab(quickStartTabs[nextIndex], true);
  });
});

document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && menuToggle.getAttribute('aria-expanded') === 'true') {
    setNavigationOpen(false);
    menuToggle.focus();
  }
});

const screenshotImages = [
  { src: 'https://github.com/user-attachments/assets/97536dca-3d0d-4fcd-80ba-7cdd4dad47b1', alt: 'Splash screen' },
  { src: 'https://github.com/user-attachments/assets/dd33b6d5-d916-44e2-8716-fa499f0a88d3', alt: 'Install & Launch' },
  { src: 'https://github.com/user-attachments/assets/bb70177a-6a09-43e7-8de6-b8d4ae8c8f46', alt: 'Main workspace' },
  { src: 'https://github.com/user-attachments/assets/f2c26422-2e6f-4653-aeb4-c1c12afd4ca3', alt: 'Generate image' },
  { src: 'https://github.com/user-attachments/assets/ed1e37cb-3e0b-43f2-9c24-79cc0c36542f', alt: 'Edit image' },
  { src: 'https://github.com/user-attachments/assets/8eaa9c25-96bd-4569-8b9c-63ffdddecb1b', alt: 'Use kanvas' },
  { src: 'https://github.com/user-attachments/assets/1433bdc1-a0d1-472c-aa80-21c6e1223cbc', alt: 'Create video' },
  { src: 'https://github.com/user-attachments/assets/b9f0a103-7099-4ae3-9928-ea3ae1204325', alt: 'Process image' },
  { src: 'https://github.com/user-attachments/assets/13e7413f-9c27-4862-b45b-dacb865e67fd', alt: 'Caption image' },
  { src: 'https://github.com/user-attachments/assets/aa16c47f-6242-4d4f-b056-c7564f386f5f', alt: 'Chat interface' },
  { src: 'https://github.com/user-attachments/assets/70721d26-aea5-4128-ba0a-046095108e70', alt: 'Scheduler & Queue management' },
  { src: 'https://github.com/user-attachments/assets/404493ca-069f-45db-bd9a-f35533965ca1', alt: 'Image gallery' },
  { src: 'https://github.com/user-attachments/assets/4c40b610-81d1-4866-ab0f-9127e0c26de3', alt: 'Mobile interface' },
];

const heroArt = document.querySelector('.hero-art');
const artToggle = heroArt.querySelector('.hero-art-toggle');
const artTitle = heroArt.querySelector('.hero-art-title');
const heroIndex = document.querySelector('.hero-index');
const heroIndexCurrent = heroIndex.querySelector('span:first-child');
const heroIndexTotal = heroIndex.querySelector('span:last-child');
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let nextScreenshot = 3;
let rotationTimer;
let rotationPaused = reducedMotion.matches;

heroIndexTotal.textContent = String(screenshotImages.length).padStart(2, '0');

function updateHeroIndex(image) {
  artTitle.textContent = image.alt;
  const screenshotIndex = screenshotImages.findIndex((screenshot) => screenshot.src === image.getAttribute('src'));
  if (screenshotIndex !== -1) heroIndexCurrent.textContent = String(screenshotIndex + 1).padStart(2, '0');
}

updateHeroIndex(heroArt.querySelector('.art-position-middle img'));

function showNextScreenshots() {
  const middleSlot = heroArt.querySelector('.art-position-middle');
  const rightSlot = heroArt.querySelector('.art-position-right');
  const leftSlot = heroArt.querySelector('.art-position-left');

  updateHeroIndex(rightSlot.querySelector('img'));
  heroArt.classList.add('is-sliding');
  middleSlot.classList.remove('art-position-middle', 'art-main');
  middleSlot.classList.add('art-position-left', 'art-float');
  rightSlot.classList.remove('art-position-right', 'art-float');
  rightSlot.classList.add('art-position-middle', 'art-main');
  leftSlot.classList.remove('art-position-left');
  leftSlot.classList.add('art-position-right');

  window.setTimeout(() => {
    const incomingScreenshot = screenshotImages[nextScreenshot];
    const image = leftSlot.querySelector('img');
    image.src = incomingScreenshot.src;
    image.alt = incomingScreenshot.alt;
    rightSlot.classList.add('is-entering');
    window.setTimeout(() => rightSlot.classList.remove('is-entering'), 700);
    nextScreenshot = (nextScreenshot + 1) % screenshotImages.length;
  }, 440);

  window.setTimeout(() => {
    heroArt.classList.remove('is-sliding');
  }, 1200);
}

function setRotationPaused(paused) {
  rotationPaused = paused;
  artToggle.setAttribute('aria-pressed', String(paused));
  artToggle.setAttribute('aria-label', paused ? 'Resume screenshot rotation' : 'Pause screenshot rotation');
  window.clearInterval(rotationTimer);
  if (!paused) rotationTimer = window.setInterval(showNextScreenshots, 4000);
}

artToggle.addEventListener('click', () => setRotationPaused(!rotationPaused));
reducedMotion.addEventListener('change', (event) => {
  if (event.matches) setRotationPaused(true);
});
setRotationPaused(rotationPaused);

const scriptLists = [
  {
    id: 'script-scroll-track',
    scripts: [
      { name: 'XYZ Grid', href: 'https://vladmandic.github.io/sdnext-docs/XYZ-Grid/' },
      { name: 'APG: Adaptive Projected Guidance', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Tag Autocomplete', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'BLIP Diffusion: Controllable Generation and Editing', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Ctrl-X: Controlling Structure and Appearance', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Custom code', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'DemoFusion: High-Resolution Image Generation', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#demofusion' },
      { name: 'Differential diffusion: Individual Pixel Strength', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Flux Tools', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'IP Adapters', href: 'https://vladmandic.github.io/sdnext-docs/IPAdapter/' },
      { name: 'IP Instruct', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'InfiniteYou: Flexible Photo Recrafting', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'InstantIR: Image Restoration', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Face: Multiple ID Transfers', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#face-script' },
      { name: 'Kohya HiRes Fix', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#kohya-hires-fix' },
      { name: 'LBM: Latent Bridge Matching', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'LEdits: Limitless Image Editing', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Loopback', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Mixture-of-Diffusers: Tile Control', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#mixture-tiling' },
      { name: 'Mixture Tiling: Scene Composition', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#mixture-tiling' },
      { name: 'MuLan: Multi Language Prompts', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#mulan' },
      { name: 'NudeNet', href: 'https://vladmandic.github.io/sdnext-docs/NudeNet/' },
      { name: 'PixelSmith', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Prompt enhance', href: 'https://vladmandic.github.io/sdnext-docs/Prompt-Enhance/' },
      { name: 'Prompt matrix', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#prompt-matrix' },
      { name: 'Prompts from file', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#prompt-from-file' },
      { name: 'PuLID: ID Customization', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Regional prompting', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#regional-prompting' },
      { name: 'ResAdapter: Domain Consistent Resolution', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#resadapter' },
      { name: 'ROCm: Advanced Config', href: 'https://vladmandic.github.io/sdnext-docs/AMD-ROCm/' },
      { name: 'SLG: Skip Layer Guidance', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'SoftFill: Inpaint with Differential diffusion', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Story mode', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Style Aligned Image Generation', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'T-Gate: Accelerate via Gating Attention', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#t-gate' },
      { name: 'LayerDiffuse: Transparent Image', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/#layerdiffuse' },
      { name: 'FreeScale: Tuning-Free Scale Fusion', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'DAAM: Diffusion Attentive Attribution Maps', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'ConsiStory: Consistent Image Generation', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Asymmetric Tiling', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'CeeTeeDees I2I folder batch inference', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Video: ModelScope', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Video: AnimateDiff', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Video: Stable Video Diffusion', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Video: VGen Image-to-Video', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
    ],
  },
  {
    id: 'process-scroll-track',
    scripts: [
      { name: 'Detailer', href: 'https://vladmandic.github.io/sdnext-docs/Detailer/' },
      { name: 'Upscale', href: 'https://vladmandic.github.io/sdnext-docs/Process/' },
      { name: 'Simple Upscale', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'SD Upscale', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'SD Ultimate Upscale', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'nVidia DLSS', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Remove background', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'NudeNet', href: 'https://vladmandic.github.io/sdnext-docs/NudeNet/' },
      { name: 'SeedVR', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'KandinskySR', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Watermark', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Color Grading', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'PixelArt', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'HDR', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'HDR: Triple Exposure', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Create Video', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Outpainting', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Outpainting alternative', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
      { name: 'Automatic Color Inpaint', href: 'https://vladmandic.github.io/sdnext-docs/Scripts/' },
    ],
  },
];

scriptLists.forEach(({ id, scripts }) => {
  const track = document.getElementById(id);
  if (!track) return;
  const fragment = document.createDocumentFragment();
  [0, 1].forEach((copy) => {
    scripts.forEach((script) => {
      const item = document.createElement('a');
      item.textContent = script.name;
      item.href = script.href;
      if (copy === 1) {
        item.setAttribute('aria-hidden', 'true');
        item.tabIndex = -1;
      }
      fragment.appendChild(item);
    });
  });
  track.appendChild(fragment);
});

// Section titles fly in from the right when they enter the viewport.
// Hidden state is applied here (not in CSS) so content stays visible without JS.
if (!reducedMotion.matches) {
  const revealTargets = document.querySelectorAll('.section-heading > div, .community-copy');
  if ('IntersectionObserver' in window) {
    const revealObserver = new IntersectionObserver((entries, observer) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-revealed');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.4 });
    revealTargets.forEach((target) => {
      const bounds = target.getBoundingClientRect();
      if (bounds.top < window.innerHeight && bounds.bottom > 0) return; // already visible on load
      target.classList.add('is-reveal-ready');
      revealObserver.observe(target);
    });
  }
}

// Card pointer effects: a spotlight follows the cursor inside cards,
// with a subtle tilt toward the pointer. Skipped for touch and reduced motion.
const cardPointerQuery = window.matchMedia('(hover: hover) and (pointer: fine)');
if (cardPointerQuery.matches && !reducedMotion.matches) {
  const interactiveCards = document.querySelectorAll('.feature-card, .model-category-card, .community-card');
  interactiveCards.forEach((card) => {
    card.addEventListener('pointermove', (event) => {
      const bounds = card.getBoundingClientRect();
      const x = event.clientX - bounds.left;
      const y = event.clientY - bounds.top;
      card.style.setProperty('--spot-x', `${x}px`);
      card.style.setProperty('--spot-y', `${y}px`);
      card.style.setProperty('--spot-opacity', '1');
      const tiltX = ((y / bounds.height) - 0.5) * -3;
      const tiltY = ((x / bounds.width) - 0.5) * 3;
      card.style.transform = `perspective(900px) rotateX(${tiltX}deg) rotateY(${tiltY}deg) translateY(-2px)`;
    });
    card.addEventListener('pointerleave', () => {
      card.style.setProperty('--spot-opacity', '0');
      card.style.transform = '';
    });
  });
}
