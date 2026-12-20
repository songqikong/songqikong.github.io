/* ============================================
   Custom Animations - Terminal/Geek Style
   ============================================ */

var CustomAnimations = {
  init: function () {
    CustomAnimations.initTerminalEffects();
    CustomAnimations.initCardInteractions();
    CustomAnimations.initCursorBlink();
    CustomAnimations.initLightbox();
  },

  // Terminal-style typing and cursor effects
  initTerminalEffects: function () {
    // Add hover command preview to sidebar labels
    document.querySelectorAll('.oc-sidebar-label').forEach(function (label) {
      label.addEventListener('mouseenter', function () {
        var original = label.textContent;
        label.setAttribute('data-original', original);
        label.textContent = '$ cat ' + original.replace('// ', '') + '/';
      });
      label.addEventListener('mouseleave', function () {
        label.textContent = label.getAttribute('data-original');
      });
    });
  },

  // Card border glow on hover
  initCardInteractions: function () {
    document.querySelectorAll('.oc-card').forEach(function (card) {
      card.addEventListener('mouseenter', function () {
        card.style.borderColor = 'var(--oc-blue)';
      });
      card.addEventListener('mouseleave', function () {
        card.style.borderColor = '';
      });
    });
  },

  // Blinking cursor at bottom
  initCursorBlink: function () {
    var cursors = document.querySelectorAll('.oc-cursor');
    cursors.forEach(function (cursor) {
      cursor.style.animation = 'oc-blink 1s step-end infinite';
    });
  },

  // Click-to-zoom lightbox for publication figures and gallery photos
  initLightbox: function () {
    var imgs = document.querySelectorAll('.pub-figure, .misc-photo img');
    if (!imgs.length) return;

    var overlay = document.createElement('div');
    overlay.className = 'oc-lightbox';
    overlay.setAttribute('role', 'dialog');
    overlay.setAttribute('aria-modal', 'true');
    overlay.setAttribute('aria-label', 'Image preview');

    var preview = document.createElement('img');
    preview.alt = '';

    var closeBtn = document.createElement('button');
    closeBtn.className = 'oc-lightbox-close';
    closeBtn.type = 'button';
    closeBtn.setAttribute('aria-label', 'Close image preview');
    closeBtn.textContent = '\u00d7';

    overlay.appendChild(preview);
    overlay.appendChild(closeBtn);
    document.body.appendChild(overlay);

    function close() {
      overlay.classList.remove('is-open');
    }

    imgs.forEach(function (img) {
      img.addEventListener('click', function () {
        preview.src = img.currentSrc || img.src;
        preview.alt = img.alt || '';
        overlay.classList.add('is-open');
      });
    });

    closeBtn.addEventListener('click', function (e) {
      e.stopPropagation();
      close();
    });

    overlay.addEventListener('click', function (e) {
      if (e.target === overlay) close();
    });

    document.addEventListener('keydown', function (e) {
      if (e.key === 'Escape' && overlay.classList.contains('is-open')) close();
    });
  }
};

document.addEventListener('DOMContentLoaded', CustomAnimations.init);
