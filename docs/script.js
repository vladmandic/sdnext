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
