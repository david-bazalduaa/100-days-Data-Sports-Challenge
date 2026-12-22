// ============================================================
// 100 Days of Data & Sports: App Logic
// ============================================================

const STORAGE_KEY = 'sports100_completed';

const PROGRESS_DATA = [
    { day: 1, phase: 1, objective: "Repo Architecture" },
    { day: 2, phase: 1, objective: "GitHub Pages Setup" },
    { day: 3, phase: 1, objective: "Progress Tracker" },
    { day: 4, phase: 1, objective: "StatsBomb Open Data" },
    { day: 5, phase: 1, objective: "nflverse Data" },
    { day: 6, phase: 1, objective: "FBref Scraper" },
    { day: 7, phase: 1, objective: "Ingestion Pipeline" },
    { day: 8, phase: 1, objective: "Football Data Quality" },
    { day: 9, phase: 1, objective: "NFL Data Quality" },
    { day: 10, phase: 1, objective: "Football Schema" },
    { day: 11, phase: 1, objective: "NFL Schema" },
    { day: 12, phase: 1, objective: "Tracking Data Intro" },
    { day: 13, phase: 1, objective: "Visualization Library" },
    { day: 14, phase: 1, objective: "Publish Phase 1" },
    { day: 15, phase: 1, objective: "Phase 1 Retrospective" },
    { day: 16, phase: 2, objective: "Shot Analysis EDA" },
    { day: 17, phase: 2, objective: "xG Features Part 1" },
    { day: 18, phase: 2, objective: "xG Geometrical Features" },
    { day: 19, phase: 2, objective: "Passing Networks" },
    { day: 20, phase: 2, objective: "NFL Offensive EDA" },
    { day: 21, phase: 2, objective: "NFL Player Features" },
    { day: 22, phase: 2, objective: "Rolling Features" },
    { day: 23, phase: 2, objective: "Per-90 and Radar Charts" },
    { day: 24, phase: 2, objective: "Pressing Analysis" },
    { day: 25, phase: 2, objective: "NFL Situational Analysis" },
    { day: 26, phase: 2, objective: "Player Heatmaps KDE" },
    { day: 27, phase: 2, objective: "Player Clustering" },
    { day: 28, phase: 2, objective: "Player Similarity Engine" },
    { day: 29, phase: 2, objective: "Project 1 README" },
    { day: 30, phase: 2, objective: "NFL Draft Combine EDA" },
    { day: 31, phase: 2, objective: "Draft Features" },
    { day: 32, phase: 2, objective: "Possession Analysis" },
    { day: 33, phase: 2, objective: "Formation Analysis" },
    { day: 34, phase: 2, objective: "Journal Post Phase 2" },
    { day: 35, phase: 2, objective: "Phase 2 Retrospective" },
    { day: 36, phase: 3, objective: "Temporal Validation Framework" },
    { day: 37, phase: 3, objective: "xG Baseline Logistic" },
    { day: 38, phase: 3, objective: "xG Boosting and Optuna" },
    { day: 39, phase: 3, objective: "xG Calibration and SHAP" },
    { day: 40, phase: 3, objective: "xG Packaging (Project 2)" },
    { day: 41, phase: 3, objective: "NFL WP and Drive Features" },
    { day: 42, phase: 3, objective: "NFL WP Baseline" },
    { day: 43, phase: 3, objective: "NFL WP and Drive Outcomes" },
    { day: 44, phase: 3, objective: "GridironML Packaging (Project 3)" },
    { day: 45, phase: 3, objective: "Match Result Features" },
    { day: 46, phase: 3, objective: "Dynamic Elo Rankings" },
    { day: 47, phase: 3, objective: "Match Result and RPS" },
    { day: 48, phase: 3, objective: "Monte Carlo Match Sim" },
    { day: 49, phase: 3, objective: "Tournament Monte Carlo Sim" },
    { day: 50, phase: 3, objective: "MLflow Experiment Tracking" },
    { day: 51, phase: 3, objective: "Draft Value Predictor" },
    { day: 52, phase: 3, objective: "DraftEdge SHAP and Packaging" },
    { day: 53, phase: 3, objective: "NFL Player Projection" },
    { day: 54, phase: 3, objective: "NFL Aging Curves" },
    { day: 55, phase: 3, objective: "Football xG Chain Value" },
    { day: 56, phase: 3, objective: "Simplified VAEP" },
    { day: 57, phase: 3, objective: "Ensemble and Stacking" },
    { day: 58, phase: 3, objective: "NFL 2025 Backtest" },
    { day: 59, phase: 3, objective: "Football Match Backtest" },
    { day: 60, phase: 3, objective: "Unified Model Benchmark" },
    { day: 61, phase: 3, objective: "Journal Post Phase 3" },
    { day: 62, phase: 3, objective: "Phase 3 Code Refactor" },
    { day: 63, phase: 3, objective: "Phase 3 Retrospective" },
    { day: 64, phase: 4, objective: "API Architecture and Schemas" },
    { day: 65, phase: 4, objective: "FastAPI: xG and NFL WP" },
    { day: 66, phase: 4, objective: "FastAPI: Draft and Sim" },
    { day: 67, phase: 4, objective: "API Tests and Benchmarks" },
    { day: 68, phase: 4, objective: "Docker Containerization" },
    { day: 69, phase: 4, objective: "CI/CD Pipeline" },
    { day: 70, phase: 4, objective: "API Cloud Deploy and Demo" },
    { day: 71, phase: 4, objective: "FootballScout Data Backend" },
    { day: 72, phase: 4, objective: "Interactive Pitch Library" },
    { day: 73, phase: 4, objective: "FootballScout App (Explorer and Compare)" },
    { day: 74, phase: 4, objective: "Live 6-League Pipeline (Top 5 + Liga MX)" },
    { day: 75, phase: 4, objective: "GamePulse App and NFL 4th-Down Engine" },
    { day: 76, phase: 4, objective: "MatchOracle Live 6-League Dashboard" },
    { day: 77, phase: 4, objective: "DraftEdge Interactive App" },
    { day: 78, phase: 4, objective: "Big 5 Leagues Scouting and Neural Embeddings" },
    { day: 79, phase: 4, objective: "Web Portal and Public Apps Deployment" },
    { day: 80, phase: 4, objective: "Player-Adjusted xG v2 (Big 5 Leagues + Physics)" },
    { day: 81, phase: 4, objective: "NFL Team-Specific vs. Global Models" },
    { day: 82, phase: 4, objective: "NFL 2026 Season Monte Carlo Forecast" },
    { day: 83, phase: 4, objective: "Daily 6-League and NFL Automation" },
    { day: 84, phase: 4, objective: "MLflow Model Registry (xG v2 + WP)" },
    { day: 85, phase: 4, objective: "Drift Monitor (2023 vs 2025)" },
    { day: 86, phase: 4, objective: "Caching and Perf Hardening" },
    { day: 87, phase: 4, objective: "Frontend UX Polish" },
    { day: 88, phase: 4, objective: "Phase 4 Engineering Journal" },
    { day: 89, phase: 4, objective: "Phase 4 Quality and Security" },
    { day: 90, phase: 4, objective: "Phase 4 Retrospective" },
    { day: 91, phase: 5, objective: "Sports Copilot Architecture (HF / LLM)" },
    { day: 92, phase: 5, objective: "RAG Knowledge Base Index" },
    { day: 93, phase: 5, objective: "NFL and Football Past/Future Agent Tools" },
    { day: 94, phase: 5, objective: "Auto-Charts and Grounding" },
    { day: 95, phase: 5, objective: "Copilot Evals and API Route" },
    { day: 96, phase: 5, objective: "Sports Copilot Chatbot UI and E2E Tests" },
    { day: 97, phase: 5, objective: "Case Studies and Docs Sync" },
    { day: 98, phase: 5, objective: "Live Demo Videos and GIFs" },
    { day: 99, phase: 5, objective: "Final QA and Resume Sync" },
    { day: 100, phase: 5, objective: "Public Launch and v1.0.0" }
];

// LocalStorage helpers
const DEFAULT_COMPLETED_DAYS = Array.from({ length: 63 }, (_, i) => i + 1);

function getCompletedDays() {
    try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (!raw) return DEFAULT_COMPLETED_DAYS;
        const parsed = JSON.parse(raw);
        return parsed.length >= DEFAULT_COMPLETED_DAYS.length ? parsed : DEFAULT_COMPLETED_DAYS;
    } catch {
        return DEFAULT_COMPLETED_DAYS;
    }
}

function saveCompletedDays(days) {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(days));
}

function isDayCompleted(day) {
    return getCompletedDays().includes(day);
}

function toggleDay(day) {
    const days = getCompletedDays();
    const idx = days.indexOf(day);
    if (idx === -1) {
        days.push(day);
    } else {
        days.splice(idx, 1);
    }
    days.sort((a, b) => a - b);
    saveCompletedDays(days);
}

// ── Build Grid ──
function buildGrid() {
    const grid = document.getElementById('grid-100');
    if (!grid) return;

    grid.innerHTML = '';
    PROGRESS_DATA.forEach(item => {
        const isCompleted = isDayCompleted(item.day);
        const cell = document.createElement('div');
        cell.className = `day-cell phase-${item.phase} ${isCompleted ? 'completed' : 'pending'}`;
        cell.textContent = item.day;
        cell.dataset.day = item.day;
        cell.title = `Day ${item.day}: ${item.objective} (Click to toggle)`;
        cell.addEventListener('click', () => {
            toggleDay(item.day);
            buildGrid();
            updateStats();
            showDetail(item);
        });
        grid.appendChild(cell);
    });
}

// ── Show Detail ──
let currentDetailDay = null;

function showDetail(item) {
    currentDetailDay = item.day;
    const isCompleted = isDayCompleted(item.day);

    const detail = document.getElementById('day-detail');
    const title = document.getElementById('detail-title');
    const obj = document.getElementById('detail-objective');
    const status = document.getElementById('detail-status');
    const toggleBtn = document.getElementById('detail-toggle');

    title.textContent = `Day ${item.day}`;
    obj.textContent = item.objective;

    status.textContent = isCompleted ? 'Completed' : 'Pending';
    status.className = `detail-status ${isCompleted ? '' : 'pending-status'}`;

    toggleBtn.textContent = isCompleted ? 'Mark as Pending' : 'Mark as Completed';
    toggleBtn.className = `detail-toggle-btn ${isCompleted ? 'is-completed' : ''}`;

    detail.classList.add('active');
}

// ── Update Stats ──
function updateStats() {
    const completed = getCompletedDays().length;
    const pct = Math.round((completed / 100) * 100);

    const statDays = document.getElementById('stat-days');
    const progressBar = document.getElementById('progress-bar');
    const progressPct = document.getElementById('progress-pct');

    if (statDays) statDays.textContent = completed;
    if (progressBar) progressBar.style.width = pct + '%';
    if (progressPct) progressPct.textContent = pct;
}

// ── Nav Scroll ──
function initNav() {
    const nav = document.getElementById('nav');
    if (!nav) return;
    window.addEventListener('scroll', () => {
        nav.classList.toggle('scrolled', window.scrollY > 20);
    });
}

// ── Close Detail ──
function initDetailClose() {
    const closeBtn = document.getElementById('day-detail-close');
    const detail = document.getElementById('day-detail');
    if (closeBtn && detail) {
        closeBtn.addEventListener('click', () => {
            detail.classList.remove('active');
        });
    }
}

// ── Toggle from Detail Panel ──
function initDetailToggle() {
    const toggleBtn = document.getElementById('detail-toggle');
    if (!toggleBtn) return;
    toggleBtn.addEventListener('click', () => {
        if (currentDetailDay === null) return;
        toggleDay(currentDetailDay);
        buildGrid();
        updateStats();
        // Re-show the detail with updated state
        const item = PROGRESS_DATA.find(d => d.day === currentDetailDay);
        if (item) showDetail(item);
    });
}

async function syncCompletedFromYaml() {
    try {
        const resp = await fetch('_data/progress.yml');
        if (!resp.ok) return;
        const text = await resp.text();
        const yamlCompleted = [];
        let currentDay = null;
        for (const line of text.split(/\r?\n/)) {
            const dayMatch = line.match(/^-\s*day:\s*(\d+)/);
            if (dayMatch) currentDay = parseInt(dayMatch[1], 10);
            if (currentDay !== null && /status:\s*["']?completed["']?/.test(line)) {
                yamlCompleted.push(currentDay);
            }
        }
        if (yamlCompleted.length > 0) {
            const merged = Array.from(new Set([...getCompletedDays(), ...yamlCompleted])).sort((a, b) => a - b);
            saveCompletedDays(merged);
            buildGrid();
            updateStats();
        }
    } catch {
        // Fallback silently to DEFAULT_COMPLETED_DAYS when opened via file://
    }
}

// ── Init ──
document.addEventListener('DOMContentLoaded', () => {
    // Seed localStorage on first visit
    if (!localStorage.getItem(STORAGE_KEY)) {
        saveCompletedDays(DEFAULT_COMPLETED_DAYS);
    }
    buildGrid();
    updateStats();
    syncCompletedFromYaml();
    initNav();
    initDetailClose();
    initDetailToggle();

    // Check for day link hash in URL (e.g. #day-5)
    const hash = window.location.hash;
    if (hash && hash.startsWith('#day-')) {
        const dayMatch = hash.match(/#day-(\d+)/);
        if (dayMatch && dayMatch[1]) {
            const dayNum = parseInt(dayMatch[1], 10);
            const item = PROGRESS_DATA.find(d => d.day === dayNum);
            if (item) {
                showDetail(item);
                // Also scroll to tracker
                const tracker = document.getElementById('tracker');
                if (tracker) {
                    tracker.scrollIntoView({ behavior: 'smooth' });
                }
            }
        }
    }
});
