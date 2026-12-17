---
layout: default
title: Reviews & Testimonials
description: "54+ verified 5.0/5.0 testimonials and reviews from engineers, researchers, and clients mentored or advised by Rishabh Misra on MentorCruise and MeetAPro - filterable by salient topics including FAANG & LLM unicorn offers, RAG & Agentic AI, ML system design, and research papers."
permalink: /reviews/
last_modified_at: 2026-12-16
---

<section class="hero-split hero-page">
  <div class="hero-left">
    <span class="eyebrow">Verified Outcomes</span>
    <h1 class="hero-headline">What Mentees &amp; Clients Say</h1>
    <p class="hero-subtext">A collection of verified reviews and testimonials from mentorship and advisory sessions. With a 5.0/5.0 average rating across platforms, I strive to provide structured, actionable, high-impact guidance.</p>
  </div>
</section>

<div class="rating-summary-banner">
  <div class="rating-main">
    <span class="stars" aria-label="5 out of 5 stars">★★★★★</span>
    <span class="rating-score">{{ site.data.reviews.summary.rating }}</span>
    <span class="rating-text">{{ site.data.reviews.summary.verified_total_display }} Verified Reviews · Top 7% Mentor Globally (MentorCruise 2025)</span>
  </div>
  <div class="rating-actions">
    <a href="https://mentorcruise.com/mentor/rishabhmisra/" target="_blank" rel="noopener">MentorCruise ↗</a>
    <a href="https://mentorcruise.com/blog/rishabh-misra-c1277/" target="_blank" rel="noopener">Mentor Spotlight ↗</a>
    <a href="https://www.meetapro.com/provider/rishabh-misra-32292" target="_blank" rel="noopener">MeetAPro ↗</a>
  </div>
</div>

<section class="reviews-synthesis-card" aria-labelledby="synthesisHeading">
  <div class="synthesis-header">
    <span class="synthesis-badge">
      <svg aria-hidden="true" width="14" height="14" viewBox="0 0 24 24" fill="currentColor">
        <path d="M12 2l2.4 7.2L22 12l-7.6 2.8L12 22l-2.4-7.2L2 12l7.6-2.8L12 2z"/>
      </svg>
      AI Synthesis · {{ site.data.reviews.summary.verified_total_display }} Verified 5.0★ Reviews
    </span>
    <span class="synthesis-source-meta">MentorCruise ({{ site.data.reviews.summary.mentorcruise_total }}) · MeetAPro ({{ site.data.reviews.summary.meetapro_total }} + Offer Appreciation)</span>
  </div>
  <h2 id="synthesisHeading" class="synthesis-heading">What Mentees &amp; Clients Highlight</h2>
  <p class="synthesis-body">
    Across 54+ verified 5.0/5.0 sessions, engineers and researchers consistently highlight <strong>structured, agenda-driven guidance</strong> paired with production depth across <strong>LLMs, RAG, recommender systems, and large-scale ML system design</strong>. Reviewers credit targeted mock interviews, resume repositioning, and deployment mentorship with helping them land <strong>FAANG MLE and LLM unicorn startup offers</strong> (including Mistral AI), pivot from traditional software engineering or academia into applied AI, and <strong>publish peer-reviewed research</strong>. Clients repeatedly call out candid gap diagnosis, custom non-generic roadmaps, and fast async unblocking between sessions.
  </p>
  <ul class="synthesis-attributes" role="list">
    {% for attr in site.data.reviews.summary.synthesis_attributes %}
    <li class="synthesis-attr">
      <svg aria-hidden="true" width="13" height="13" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="4 10.5 8 14.5 16 6.5"/>
      </svg>
      <span>{{ attr }}</span>
    </li>
    {% endfor %}
  </ul>
</section>

<section class="reviews-topics-section" aria-labelledby="topicsHeading">
  <div class="topics-header-row">
    <h2 id="topicsHeading" class="topics-heading">Read reviews that mention</h2>
    <span class="topics-hint">Select a topic to filter &amp; highlight relevant quotes</span>
  </div>

  <div class="topic-chips-group" role="group" aria-labelledby="topicsHeading">
    <button type="button" class="topic-chip active" aria-pressed="true" data-topic="all" data-label="All Reviews" data-summary="">
      <svg class="topic-chip-check" aria-hidden="true" width="13" height="13" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="4 10.5 8 14.5 16 6.5"/>
      </svg>
      <span>All Reviews</span>
      <span class="topic-chip-count" data-topic-count="all">{{ site.data.reviews.items | size }}</span>
    </button>
    {% for topic in site.data.reviews.topics %}
    <button type="button" class="topic-chip" aria-pressed="false" data-topic="{{ topic.slug }}" data-label="{{ topic.label | escape }}" data-summary="{{ topic.summary | escape }}">
      <svg class="topic-chip-check" aria-hidden="true" width="13" height="13" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="4 10.5 8 14.5 16 6.5"/>
      </svg>
      <span>{{ topic.label }}</span>
      <span class="topic-chip-count" data-topic-count="{{ topic.slug }}">0</span>
    </button>
    {% endfor %}
  </div>

  <div class="topic-insight-bar" id="topicInsightBar" hidden>
    <div class="topic-insight-copy">
      <span class="topic-insight-label" id="topicInsightLabel"></span>
      <p class="topic-insight-text" id="topicInsightText"></p>
    </div>
    <button type="button" class="topic-clear-btn" id="clearTopicBtn">Clear filter</button>
  </div>
</section>

<div class="reviews-controls-bar">
  <p class="reviews-status" id="reviewsStatus" role="status" aria-live="polite">Showing 36 featured reviews (plus 13 brief 5-star ratings)</p>
  <div class="platform-filter-group" role="group" aria-label="Filter reviews by platform">
    <span class="platform-filter-label" aria-hidden="true">Platform:</span>
    <button type="button" class="platform-pill active" aria-pressed="true" data-platform="all">
      All <span class="platform-pill-count" data-platform-count="all"></span>
    </button>
    <button type="button" class="platform-pill" aria-pressed="false" data-platform="meetapro">
      MeetAPro <span class="platform-pill-count" data-platform-count="meetapro"></span>
    </button>
    <button type="button" class="platform-pill" aria-pressed="false" data-platform="mentorcruise">
      MentorCruise <span class="platform-pill-count" data-platform-count="mentorcruise"></span>
    </button>
  </div>
</div>

<div class="reviews-empty-state" id="reviewsEmpty" hidden>
  <p id="reviewsEmptyText">No reviews match this combination of topic and platform.</p>
  <button type="button" class="archive-toggle-btn" id="resetEmptyBtn">Show all platforms for this topic</button>
</div>

<div class="reviews-masonry" id="reviewsGrid" data-active-topic="all">
  {% for review in site.data.reviews.items %}
  {% assign rendered_quote = review.quote | escape %}
  {% if review.highlights %}
    {% for hl in review.highlights %}
      {% assign escaped_phrase = hl.phrase | escape %}
      {% capture mark_html %}<mark class="review-highlight" data-hl-topics="{{ hl.topics }}">{{ escaped_phrase }}</mark>{% endcapture %}
      {% assign rendered_quote = rendered_quote | replace_first: escaped_phrase, mark_html %}
    {% endfor %}
  {% endif %}
  <article class="review-card {{ review.platform }}" data-platform="{{ review.platform }}" data-tier="{{ review.tier }}" data-topics="{{ review.topics | join: ' ' }}">
    <div class="review-card-head">
      <div class="review-stars" aria-label="5 out of 5 stars">★★★★★</div>
      {% if review.context != "" or review.date != "" %}
      <span class="review-context">
        {%- if review.context != "" -%}{{ review.context }}{%- endif -%}
        {%- if review.context != "" and review.date != "" %} · {% endif -%}
        {%- if review.date != "" -%}{{ review.date }}{%- endif -%}
      </span>
      {% endif %}
    </div>
    <p class="review-text">"{{ rendered_quote }}"</p>
    <div class="review-meta">
      <div class="review-meta-primary">
        <span class="reviewer-name">{{ review.reviewer | escape }}</span>
        <span class="platform-badge {{ review.platform }}">{{ review.platform_label }}</span>
      </div>
      {% if review.topics.size > 0 %}
      <div class="review-topic-tags">
        {% for slug in review.topics %}
          {% assign topic_obj = site.data.reviews.topics | where: "slug", slug | first %}
          {% if topic_obj %}
          <button type="button" class="review-topic-tag" data-topic-jump="{{ slug }}">{{ topic_obj.short_label }}</button>
          {% endif %}
        {% endfor %}
      </div>
      {% endif %}
    </div>
  </article>
  {% endfor %}
</div>

<div class="brief-reviews-footer" id="briefToggleWrap">
  <button type="button" class="archive-toggle-btn" id="toggleBriefBtn" aria-expanded="false">
    Show 13 additional brief 5-star ratings +
  </button>
  <p class="brief-ratings-note">
    Plus {{ site.data.reviews.summary.star_only_ratings_count }} verified 5.0 star-only ratings across MentorCruise (including 3-month Pro mentorship) and MeetAPro - {{ site.data.reviews.summary.verified_total_exact }} verified ratings &amp; testimonials total.
  </p>
</div>

<section class="reviews-cta-panel" aria-labelledby="reviewsCtaHeading">
  <div class="reviews-cta-head">
    <span class="eyebrow">Work With Rishabh</span>
    <h2 id="reviewsCtaHeading">Choose the Right Format for Your Goal</h2>
  </div>
  <div class="reviews-cta-grid">
    <div class="reviews-cta-track">
      <span class="reviews-cta-kicker">Single Session</span>
      <h3>Mock Interviews &amp; Resume Audits</h3>
      <p>Targeted 30-90 min ML system design mocks, RAG/LLM prep, coding drills, or laser-focused resume rewrites.</p>
      <a href="https://www.meetapro.com/provider/rishabh-misra-32292" target="_blank" rel="noopener" class="btn-solid">Book on MeetAPro ↗</a>
    </div>
    <div class="reviews-cta-track">
      <span class="reviews-cta-kicker">Ongoing 1:1 Mentorship</span>
      <h3>Roadmaps, Pivots &amp; Research</h3>
      <p>Multi-month personalized curricula for Staff/Principal transitions, LLM/Agentic AI mastery, and publishing papers.</p>
      <a href="https://mentorcruise.com/mentor/rishabhmisra/" target="_blank" rel="noopener" class="btn-outline">Apply on MentorCruise ↗</a>
    </div>
    <div class="reviews-cta-track">
      <span class="reviews-cta-kicker">Afterdays · Teams &amp; Startups</span>
      <h3>Architecture Advisory &amp; Training</h3>
      <p>Hands-on LLM inference, RAG, recommender architecture audits, and corporate engineering enablement.</p>
      <a href="{{ site.baseurl }}/collaborate/#advisory" class="btn-outline">Explore Advisory →</a>
    </div>
  </div>
</section>

<script>
(function () {
  const grid = document.getElementById('reviewsGrid');
  if (!grid) return;

  const allCards = Array.from(grid.querySelectorAll('.review-card'));
  const topicChipsGroup = document.querySelector('.topic-chips-group');
  const topicChips = Array.from(document.querySelectorAll('.topic-chip[data-topic]'));
  const platformGroup = document.querySelector('.platform-filter-group');
  const platformBtns = Array.from(document.querySelectorAll('.platform-pill[data-platform]'));
  const insightBar = document.getElementById('topicInsightBar');
  const insightLabel = document.getElementById('topicInsightLabel');
  const insightText = document.getElementById('topicInsightText');
  const clearTopicBtn = document.getElementById('clearTopicBtn');
  const statusEl = document.getElementById('reviewsStatus');
  const emptyEl = document.getElementById('reviewsEmpty');
  const emptyTextEl = document.getElementById('reviewsEmptyText');
  const resetEmptyBtn = document.getElementById('resetEmptyBtn');
  const briefWrap = document.getElementById('briefToggleWrap');
  const toggleBriefBtn = document.getElementById('toggleBriefBtn');

  const validTopics = new Set(topicChips.map(b => b.getAttribute('data-topic')));
  const validPlatforms = new Set(['all', 'meetapro', 'mentorcruise']);

  const cardMeta = allCards.map(card => ({
    el: card,
    platform: card.getAttribute('data-platform') || 'meetapro',
    tier: card.getAttribute('data-tier') || 'standard',
    topics: new Set((card.getAttribute('data-topics') || '').split(/\s+/).filter(Boolean)),
    weight: 155 + (card.querySelector('.review-text') ? card.querySelector('.review-text').textContent.trim().length : 0)
  }));

  const params = new URLSearchParams(window.location.search);
  const urlTopic = params.get('topic');
  const urlPlatform = params.get('platform');

  let currentTopic = (urlTopic && validTopics.has(urlTopic)) ? urlTopic : 'all';
  let currentPlatform = (urlPlatform && validPlatforms.has(urlPlatform)) ? urlPlatform : 'all';
  let showBrief = false;

  function matchesTopic(item, topic) {
    return topic === 'all' || item.topics.has(topic);
  }

  function matchesPlatform(item, platform) {
    return platform === 'all' || item.platform === platform;
  }

  function syncUrl() {
    const next = new URLSearchParams(window.location.search);
    if (currentTopic === 'all') next.delete('topic');
    else next.set('topic', currentTopic);

    if (currentPlatform === 'all') next.delete('platform');
    else next.set('platform', currentPlatform);

    const qs = next.toString();
    const targetUrl = window.location.pathname + (qs ? '?' + qs : '') + window.location.hash;
    window.history.replaceState(null, '', targetUrl);
  }

  function updateCounts() {
    // Topic chip counts always reflect total corpus matches (so visitors see full signal per topic)
    topicChips.forEach(btn => {
      const slug = btn.getAttribute('data-topic');
      const countEl = btn.querySelector('[data-topic-count]');
      if (!countEl) return;
      const count = slug === 'all'
        ? cardMeta.length
        : cardMeta.filter(item => item.topics.has(slug)).length;
      countEl.textContent = count;
    });

    // Platform counts reflect the currently selected topic
    const topicPool = cardMeta.filter(item => matchesTopic(item, currentTopic));
    const counts = {
      all: topicPool.length,
      meetapro: topicPool.filter(item => item.platform === 'meetapro').length,
      mentorcruise: topicPool.filter(item => item.platform === 'mentorcruise').length
    };
    platformBtns.forEach(btn => {
      const p = btn.getAttribute('data-platform');
      const countEl = btn.querySelector('[data-platform-count]');
      if (countEl && p in counts) {
        countEl.textContent = counts[p];
      }
    });
  }

  function updateControlsUi() {
    let activeChipEl = null;
    topicChips.forEach(btn => {
      const isSelected = btn.getAttribute('data-topic') === currentTopic;
      btn.classList.toggle('active', isSelected);
      btn.setAttribute('aria-pressed', String(isSelected));
      if (isSelected) activeChipEl = btn;
    });

    platformBtns.forEach(btn => {
      const isSelected = btn.getAttribute('data-platform') === currentPlatform;
      btn.classList.toggle('active', isSelected);
      btn.setAttribute('aria-pressed', String(isSelected));
    });

    // Highlight active card micro-tags
    allCards.forEach(card => {
      card.querySelectorAll('.review-topic-tag[data-topic-jump]').forEach(tag => {
        const isActive = currentTopic !== 'all' && tag.getAttribute('data-topic-jump') === currentTopic;
        tag.classList.toggle('is-active', isActive);
      });
    });

    if (insightBar && insightLabel && insightText) {
      if (currentTopic === 'all' || !activeChipEl) {
        insightBar.hidden = true;
      } else {
        insightLabel.textContent = activeChipEl.getAttribute('data-label') || '';
        insightText.textContent = activeChipEl.getAttribute('data-summary') || '';
        insightBar.hidden = false;
      }
    }
  }

  function renderDom() {
    grid.setAttribute('data-active-topic', currentTopic);

    const matched = cardMeta.filter(item => matchesTopic(item, currentTopic) && matchesPlatform(item, currentPlatform));
    const useBriefCollapse = currentTopic === 'all';
    const briefInMatched = matched.filter(item => item.tier === 'brief');
    const visible = (useBriefCollapse && !showBrief)
      ? matched.filter(item => item.tier !== 'brief')
      : matched;

    // Empty state handling
    if (emptyEl) {
      if (matched.length === 0) {
        emptyEl.hidden = false;
        const activeChip = topicChips.find(b => b.getAttribute('data-topic') === currentTopic);
        const topicName = activeChip ? activeChip.getAttribute('data-label') : currentTopic;
        const platName = currentPlatform === 'mentorcruise' ? 'MentorCruise' : 'MeetAPro';
        if (emptyTextEl) {
          emptyTextEl.textContent = 'No ' + platName + '-only reviews tagged under "' + topicName + '".';
        }
      } else {
        emptyEl.hidden = true;
      }
    }

    // Status announcement
    if (statusEl) {
      const activeChip = topicChips.find(b => b.getAttribute('data-topic') === currentTopic);
      const topicName = activeChip ? activeChip.getAttribute('data-label') : '';
      const platSuffix = currentPlatform === 'all'
        ? ''
        : ' on ' + (currentPlatform === 'mentorcruise' ? 'MentorCruise' : 'MeetAPro');

      if (matched.length === 0) {
        statusEl.textContent = 'Showing 0 reviews';
      } else if (currentTopic === 'all') {
        if (!showBrief && briefInMatched.length > 0) {
          statusEl.textContent = 'Showing ' + visible.length + ' featured reviews' + platSuffix + ' (plus ' + briefInMatched.length + ' brief 5-star ratings)';
        } else {
          statusEl.textContent = 'Showing all ' + visible.length + ' written reviews' + platSuffix;
        }
      } else {
        const noun = visible.length === 1 ? 'review' : 'reviews';
        statusEl.textContent = 'Showing ' + visible.length + ' ' + noun + ' mentioning "' + topicName + '"' + platSuffix;
      }
    }

    // Brief ratings toggle visibility
    if (briefWrap && toggleBriefBtn) {
      if (useBriefCollapse && briefInMatched.length > 0) {
        briefWrap.hidden = false;
        toggleBriefBtn.hidden = false;
        toggleBriefBtn.setAttribute('aria-expanded', String(showBrief));
        toggleBriefBtn.textContent = showBrief
          ? 'Hide ' + briefInMatched.length + ' brief 5-star ratings -'
          : 'Show ' + briefInMatched.length + ' additional brief 5-star ratings +';
      } else if (currentTopic === 'all') {
        briefWrap.hidden = false;
        toggleBriefBtn.hidden = true;
      } else {
        briefWrap.hidden = true;
      }
    }

    // Balanced 2-column masonry layout
    const isSingleCol = window.matchMedia('(max-width: 920px)').matches;
    grid.innerHTML = '';

    if (visible.length === 0) return;

    if (isSingleCol || visible.length === 1) {
      const col = document.createElement('div');
      col.className = 'reviews-col';
      visible.forEach(item => {
        item.el.hidden = false;
        col.appendChild(item.el);
      });
      grid.appendChild(col);
      return;
    }

    const colLeft = document.createElement('div');
    const colRight = document.createElement('div');
    colLeft.className = 'reviews-col';
    colRight.className = 'reviews-col';
    grid.appendChild(colLeft);
    grid.appendChild(colRight);

    let hLeft = 0;
    let hRight = 0;
    visible.forEach(item => {
      item.el.hidden = false;
      if (hLeft <= hRight) {
        colLeft.appendChild(item.el);
        hLeft += item.weight;
      } else {
        colRight.appendChild(item.el);
        hRight += item.weight;
      }
    });
  }

  function renderAll(animate) {
    updateCounts();
    updateControlsUi();
    syncUrl();
    const canTransition = animate
      && typeof document.startViewTransition === 'function'
      && window.matchMedia('(prefers-reduced-motion: no-preference)').matches;
    if (canTransition) {
      document.startViewTransition(renderDom);
    } else {
      renderDom();
    }
  }

  function selectTopic(slug, scrollToBar) {
    const nextTopic = (slug === currentTopic && slug !== 'all') ? 'all' : slug;
    currentTopic = validTopics.has(nextTopic) ? nextTopic : 'all';

    // If a primary topic chip has 0 matches on a narrowed secondary platform, reset platform to all so the click always delivers reviews
    if (currentTopic !== 'all' && currentPlatform !== 'all') {
      const hasMatch = cardMeta.some(item => matchesTopic(item, currentTopic) && matchesPlatform(item, currentPlatform));
      if (!hasMatch) {
        currentPlatform = 'all';
      }
    }

    renderAll(true);

    if (scrollToBar && topicChipsGroup) {
      const rect = topicChipsGroup.getBoundingClientRect();
      if (rect.top < 72) {
        topicChipsGroup.scrollIntoView({ behavior: window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'center' });
      }
    }
  }

  if (topicChipsGroup) {
    topicChipsGroup.addEventListener('click', function (e) {
      const btn = e.target.closest('.topic-chip[data-topic]');
      if (!btn) return;
      selectTopic(btn.getAttribute('data-topic') || 'all', false);
    });
  }

  if (clearTopicBtn) {
    clearTopicBtn.addEventListener('click', function () {
      currentTopic = 'all';
      renderAll(true);
    });
  }

  if (platformGroup) {
    platformGroup.addEventListener('click', function (e) {
      const btn = e.target.closest('.platform-pill[data-platform]');
      if (!btn) return;
      currentPlatform = btn.getAttribute('data-platform') || 'all';
      renderAll(true);
    });
  }

  if (resetEmptyBtn) {
    resetEmptyBtn.addEventListener('click', function () {
      currentPlatform = 'all';
      renderAll(true);
    });
  }

  if (toggleBriefBtn) {
    toggleBriefBtn.addEventListener('click', function () {
      showBrief = !showBrief;
      renderAll(true);
    });
  }

  grid.addEventListener('click', function (e) {
    const tagBtn = e.target.closest('.review-topic-tag[data-topic-jump]');
    if (!tagBtn) return;
    const slug = tagBtn.getAttribute('data-topic-jump');
    if (slug) {
      selectTopic(slug, true);
    }
  });

  renderAll(false);
  window.matchMedia('(max-width: 920px)').addEventListener('change', function () {
    renderDom();
  });
})();
</script>
