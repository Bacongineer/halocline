(function () {
  "use strict";

  var doc = document;
  var root = doc.documentElement;
  var header = doc.querySelector(".site-head");
  var nav = doc.querySelector(".site-nav");
  var menuButton = doc.querySelector(".menu-toggle");
  var settings = doc.querySelector(".settings");
  var settingsPanel = settings ? settings.querySelector(".settings-panel") : null;
  var footer = doc.querySelector(".site-foot");
  var gauge = doc.querySelector(".gauge");
  var rail = doc.getElementById("page-rail");
  var menuToc = doc.getElementById("menu-toc");
  var progress = doc.querySelector(".read-progress");
  var mobile = window.matchMedia("(max-width: 900px)");
  var storedKey = "halocline:reading";

  function setHeaderHeight() {
    if (header) {
      root.style.setProperty("--header-h", header.offsetHeight + "px");
    }
  }

  // reading settings

  function readSettings() {
    try {
      return JSON.parse(localStorage.getItem(storedKey) || "{}") || {};
    } catch (e) {
      return {};
    }
  }

  function saveSettings(value) {
    try {
      localStorage.setItem(storedKey, JSON.stringify(value));
    } catch (e) {}
  }

  function applySettings(value) {
    if (value && (value.textSize === "compact" || value.textSize === "large")) {
      root.dataset.textSize = value.textSize;
    } else {
      delete root.dataset.textSize;
    }
    if (value && value.density === "compact") {
      root.dataset.density = "compact";
    } else {
      delete root.dataset.density;
    }
    if (value && value.reduceMotion) {
      root.dataset.motion = "reduced";
    } else {
      delete root.dataset.motion;
    }
  }

  function formSettings() {
    var text = settingsPanel ? settingsPanel.querySelector('input[name="text-size"]:checked') : null;
    var density = settingsPanel ? settingsPanel.querySelector('input[name="density"]:checked') : null;
    var motion = settingsPanel ? settingsPanel.querySelector('input[name="reduce-motion"]') : null;
    return {
      textSize: text && (text.value === "compact" || text.value === "large") ? text.value : "",
      density: density && density.value === "compact" ? "compact" : "",
      reduceMotion: !!(motion && motion.checked)
    };
  }

  function syncSettings(value) {
    if (!settingsPanel) {
      return;
    }
    var textValue = value && (value.textSize === "compact" || value.textSize === "large") ? value.textSize : "standard";
    var densityValue = value && value.density === "compact" ? "compact" : "comfortable";
    var text = settingsPanel.querySelector('input[name="text-size"][value="' + textValue + '"]');
    var density = settingsPanel.querySelector('input[name="density"][value="' + densityValue + '"]');
    var motion = settingsPanel.querySelector('input[name="reduce-motion"]');
    if (text) text.checked = true;
    if (density) density.checked = true;
    if (motion) motion.checked = !!(value && value.reduceMotion);
  }

  var currentSettings = readSettings();
  applySettings(currentSettings);
  syncSettings(currentSettings);

  if (settingsPanel) {
    settingsPanel.addEventListener("change", function () {
      var value = formSettings();
      saveSettings(value);
      applySettings(value);
      setHeaderHeight();
    });
    var reset = settingsPanel.querySelector(".settings-reset");
    if (reset) {
      reset.addEventListener("click", function () {
        try {
          localStorage.removeItem(storedKey);
        } catch (e) {}
        applySettings({});
        syncSettings({});
        setHeaderHeight();
      });
    }
  }

  if (settings) {
    doc.addEventListener("click", function (event) {
      if (!settings.contains(event.target)) {
        settings.open = false;
      }
    });
  }

  // header state and reading progress

  var scrolled = false;

  function updateChrome() {
    if (!header) {
      return;
    }
    var y = window.scrollY || window.pageYOffset || 0;
    var next = y > 12;
    if (next !== scrolled) {
      scrolled = next;
      header.classList.toggle("is-scrolled", next);
      setHeaderHeight();
    }
    if (progress) {
      var max = doc.documentElement.scrollHeight - window.innerHeight;
      progress.style.width = (max > 0 ? Math.min(100, (y / max) * 100) : 0) + "%";
    }
  }

  window.addEventListener("scroll", updateChrome, { passive: true });
  window.addEventListener("resize", setHeaderHeight);
  setHeaderHeight();
  updateChrome();

  // mobile menu and grouped navigation

  function closeGroups(except) {
    Array.prototype.forEach.call(doc.querySelectorAll(".nav-group"), function (group) {
      if (group === except) {
        return;
      }
      group.dataset.open = "false";
      var button = group.querySelector(".nav-group-button");
      if (button) {
        button.setAttribute("aria-expanded", "false");
      }
    });
  }

  function setMenu(open) {
    if (!header || !menuButton) {
      return;
    }
    header.dataset.menu = open ? "open" : "closed";
    menuButton.setAttribute("aria-expanded", open ? "true" : "false");
    doc.body.classList.toggle("menu-open", open);
    if (!open) {
      closeGroups();
    }
  }

  if (menuButton) {
    menuButton.addEventListener("click", function () {
      setMenu(header.dataset.menu !== "open");
    });
  }

  if (nav) {
    nav.addEventListener("click", function (event) {
      var link = event.target.closest ? event.target.closest("a") : null;
      if (link) {
        setMenu(false);
      }
    });
  }

  Array.prototype.forEach.call(doc.querySelectorAll(".nav-group"), function (group) {
    var button = group.querySelector(".nav-group-button");
    var panel = group.querySelector(".nav-panel");
    if (!button || !panel) {
      return;
    }

    function setGroup(open) {
      group.dataset.open = open ? "true" : "false";
      button.setAttribute("aria-expanded", open ? "true" : "false");
    }

    button.addEventListener("click", function (event) {
      event.stopPropagation();
      if (mobile.matches) {
        var open = group.dataset.open !== "true";
        closeGroups(group);
        setGroup(open);
      } else {
        setGroup(true);
      }
    });

    group.addEventListener("pointerenter", function () {
      if (!mobile.matches) {
        setGroup(true);
      }
    });
    group.addEventListener("pointerleave", function () {
      if (!mobile.matches) {
        setGroup(false);
      }
    });
    group.addEventListener("focusin", function () {
      if (!mobile.matches) {
        setGroup(true);
      }
    });
    group.addEventListener("focusout", function (event) {
      if (!mobile.matches && !group.contains(event.relatedTarget)) {
        setGroup(false);
      }
    });
  });

  doc.addEventListener("click", function (event) {
    if (event.target.closest && event.target.closest(".nav-group")) {
      return;
    }
    closeGroups();
  });

  doc.addEventListener("keydown", function (event) {
    if (event.key !== "Escape") {
      return;
    }
    var wasOpen = header && header.dataset.menu === "open";
    setMenu(false);
    closeGroups();
    if (settings) {
      settings.open = false;
    }
    if (wasOpen && menuButton) {
      menuButton.focus();
    }
  });

  function onMobileChange() {
    if (!mobile.matches) {
      setMenu(false);
    }
  }

  if (mobile.addEventListener) {
    mobile.addEventListener("change", onMobileChange);
  } else if (mobile.addListener) {
    mobile.addListener(onMobileChange);
  }

  // section list: page rail, mobile table of contents, heading links

  function slugify(text) {
    return text.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 60);
  }

  var headings = Array.prototype.slice.call(doc.querySelectorAll("main h2")).filter(function (heading) {
    return heading.textContent.trim().length > 0;
  });
  var usedIds = {};

  headings.forEach(function (heading) {
    if (!heading.id) {
      var base = slugify(heading.textContent) || "section";
      var id = base;
      var n = 2;
      while (usedIds[id] || (doc.getElementById(id) && doc.getElementById(id) !== heading)) {
        id = base + "-" + n;
        n += 1;
      }
      heading.id = id;
    }
    usedIds[heading.id] = true;
  });

  function linkFor(heading) {
    var link = doc.createElement("a");
    link.href = "#" + heading.id;
    link.textContent = heading.textContent.trim();
    return link;
  }

  function buildToc(target, withTop) {
    if (!target || !headings.length) {
      return;
    }
    var title = doc.createElement("p");
    title.className = "page-rail-title";
    title.textContent = "On this page";
    var list = doc.createElement("ol");
    headings.forEach(function (heading) {
      var item = doc.createElement("li");
      item.appendChild(linkFor(heading));
      list.appendChild(item);
    });
    target.appendChild(title);
    target.appendChild(list);
    if (withTop) {
      var top = doc.createElement("a");
      top.className = "page-rail-top";
      top.href = "#main";
      top.textContent = "Top";
      target.appendChild(top);
    }
    target.hidden = false;
  }

  buildToc(rail, true);
  if (!doc.body.classList.contains("page-index")) {
    buildToc(menuToc, false);
  }

  headings.forEach(function (heading) {
    var link = doc.createElement("a");
    link.className = "heading-link";
    link.href = "#" + heading.id;
    link.setAttribute("aria-label", "Link to this section");
    link.textContent = "#";
    heading.appendChild(link);
  });

  var tocLinks = Array.prototype.slice.call(doc.querySelectorAll(".page-rail ol a, .menu-toc ol a"));

  function setActive(id) {
    tocLinks.forEach(function (link) {
      if (link.getAttribute("href") === "#" + id) {
        link.setAttribute("aria-current", "true");
      } else {
        link.removeAttribute("aria-current");
      }
    });
  }

  if (tocLinks.length && "IntersectionObserver" in window) {
    var activeId = headings.length ? headings[0].id : "";
    var sectionObserver = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          activeId = entry.target.id;
          setActive(activeId);
        }
      });
    }, { rootMargin: "-15% 0px -70% 0px" });
    headings.forEach(function (heading) {
      sectionObserver.observe(heading);
    });
    setActive(activeId);
  }

  // copy buttons on commands

  function copyFallback(text, done) {
    var area = doc.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.position = "fixed";
    area.style.opacity = "0";
    doc.body.appendChild(area);
    area.select();
    try {
      doc.execCommand("copy");
      done();
    } catch (e) {}
    doc.body.removeChild(area);
  }

  Array.prototype.forEach.call(doc.querySelectorAll("main pre"), function (pre) {
    var code = pre.querySelector("code");
    if (!code) {
      return;
    }
    var button = doc.createElement("button");
    button.type = "button";
    button.className = "copy-code";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy this command");
    button.addEventListener("click", function () {
      var text = code.innerText || code.textContent || "";
      var done = function () {
        button.textContent = "Copied";
        window.setTimeout(function () {
          button.textContent = "Copy";
        }, 1400);
      };
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(done).catch(function () {
          copyFallback(text, done);
        });
      } else {
        copyFallback(text, done);
      }
    });
    pre.appendChild(button);
  });

  // depth gauge

  var requestGauge = function () {};

  if (gauge) {
    var needle = gauge.querySelector(".gauge-needle");
    var readout = gauge.querySelector(".gauge-readout");
    var ticks = Array.prototype.slice.call(gauge.querySelectorAll(".gauge-ticks li"));
    var top = Number(gauge.getAttribute("data-top")) || 1;
    var layers = Array.prototype.slice.call(doc.querySelectorAll("[data-depth]"));
    var ticking = false;

    var place = function () {
      ticking = false;
      var mark = window.scrollY + window.innerHeight * 0.35;
      var current = layers[0];
      var currentIndex = 0;
      var next = null;
      for (var i = 0; i < layers.length; i += 1) {
        if (layers[i].offsetTop <= mark) {
          current = layers[i];
          currentIndex = i;
          next = layers[i + 1] || null;
        }
      }
      if (!current) {
        return;
      }
      var start = current.offsetTop;
      var end = next ? next.offsetTop : doc.documentElement.scrollHeight;
      var span = Math.max(1, end - start);
      var t = Math.min(1, Math.max(0, (mark - start) / span));
      var from = Number(current.getAttribute("data-depth")) || 0;
      var to = next ? Number(next.getAttribute("data-depth")) || from : from;
      var depth = Math.round(from + (to - from) * t);
      var frac = Math.min(1, Math.max(0, depth / top));
      needle.style.top = (frac * 100).toFixed(3) + "%";
      readout.textContent = depth.toLocaleString("en-US") + " tokens";
      gauge.style.setProperty("--fill", (frac * 100).toFixed(3) + "%");
      ticks.forEach(function (tick, index) {
        tick.classList.toggle("is-active", index === currentIndex);
      });
    };

    var request = function () {
      if (!ticking) {
        ticking = true;
        window.requestAnimationFrame(place);
      }
    };

    requestGauge = request;
    window.addEventListener("scroll", request, { passive: true });
    window.addEventListener("resize", request);
    place();
  }

  // hide the fixed rails when the footer arrives

  if (footer && "IntersectionObserver" in window) {
    var floats = [gauge, rail].filter(Boolean);
    if (floats.length) {
      var footerObserver = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          floats.forEach(function (node) {
            node.classList.toggle("is-hidden", entry.isIntersecting);
          });
        });
      }, { rootMargin: "0px 0px -10% 0px" });
      footerObserver.observe(footer);
    }
  }

  // chart tooltip

  var tip = doc.querySelector(".chart-tip");
  if (tip) {
    var hide = function () {
      tip.classList.remove("on");
      tip.textContent = "";
    };
    var show = function (target, x, y) {
      var label = target.getAttribute("data-label");
      if (!label) {
        return;
      }
      tip.textContent = label;
      tip.style.left = x + "px";
      tip.style.top = y + "px";
      tip.classList.add("on");
    };

    Array.prototype.forEach.call(doc.querySelectorAll(".chart .hover"), function (node) {
      node.addEventListener("pointerenter", function (event) {
        show(node, event.clientX, event.clientY);
      });
      node.addEventListener("pointermove", function (event) {
        if (tip.classList.contains("on")) {
          tip.style.left = event.clientX + "px";
          tip.style.top = event.clientY + "px";
        }
      });
      node.addEventListener("pointerleave", hide);
      node.addEventListener("focus", function () {
        var box = node.getBoundingClientRect();
        show(node, box.left + box.width / 2, box.top);
      });
      node.addEventListener("blur", hide);
    });
  }
})();
