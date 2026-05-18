// EV charge optimizer — interactive viewer.
// Hydrates the Pareto scatter, the budget slider, the solution picker,
// the KPI grid, and the Leaflet map from two JSON endpoints.

(function () {
    const root = document.querySelector('.viewer');
    if (!root) return;
    const RUN_ID = root.dataset.runId;

    const $ = (id) => document.getElementById(id);
    const fmt0 = (x) => x.toLocaleString('zh-CN', { maximumFractionDigits: 0 });
    const fmt1 = (x) => x.toLocaleString('zh-CN', { maximumFractionDigits: 1 });
    // Auto-unit formatter for wait time (minutes input).
    // Below 1 min we show seconds; the thesis baseline solutions sit around
    // 0.04–0.27 min average wait, so seconds give them visible precision
    // instead of squeezing them all to "< 0.1".
    const fmtWait = (mins) => {
        if (mins < 1) {
            const s = mins * 60;
            return s < 1 ? '< 1 秒' : `${s.toFixed(s < 10 ? 1 : 0)} 秒`;
        }
        if (mins < 10) return `${mins.toFixed(1)} 分`;
        return `${Math.round(mins)} 分`;
    };
    // Status label from utilization ρ — drops the "0 min" mystery by giving
    // operational context.
    const congestionLabel = (rho) => {
        if (rho < 0.5) return { text: '轻载', cls: 'tag-good' };
        if (rho < 0.75) return { text: '中负载', cls: 'tag-mid' };
        if (rho < 0.9) return { text: '繁忙', cls: 'tag-warn' };
        return { text: '高负载', cls: 'tag-hot' };
    };

    let solutions = [];      // full list
    let visibleIds = [];     // ids passing budget filter
    let currentId = null;
    let reps = [];
    let chartRange = null;   // {xmin, xmax, ymin, ymax} — fixed at init, never auto-refit
    let chartInitialized = false;

    // ------------------------------------------------------------------
    // KPI rendering
    // ------------------------------------------------------------------
    const KPI_DEFS = [
        { key: 'capex_net_wan', label: '一次性净投资', unit: '万元', primary: true },
        { key: 'z2_hours', label: '系统日总耗时', unit: '小时/天', primary: true, fromTop: true },
        { key: 'stations', label: '建设站数', unit: '座' },
        { key: 'piles', label: '总充电桩', unit: '个' },
        { key: 'avg_piles', label: '单站平均桩', unit: '个' },
        { key: 'avg_wait_min', label: '平均排队', unit: '分钟', isMinutes: true },
        { key: 'avg_travel_min', label: '平均行驶', unit: '分钟', isMinutes: true },
        { key: 'max_wait_min', label: '最大单站等待', unit: '分钟', isMinutes: true },
        { key: 'capex_total_wan', label: '总投资', unit: '万元' },
        { key: 'capex_subsidy_wan', label: '建设补贴', unit: '万元' },
        { key: 'opex_maint_wan_yr', label: '年维护', unit: '万元/年' },
    ];

    function renderKpi(detail) {
        const grid = $('kpi-grid');
        const flat = Object.assign({ z2_hours: detail.z2_hours }, detail.kpi);
        grid.innerHTML = KPI_DEFS.map((d) => {
            const v = flat[d.key];
            if (v === undefined || v === null) return '';
            let display, unit = d.unit;
            if (typeof v !== 'number') {
                display = v;
            } else if (d.isMinutes) {
                // fmtWait already attaches its own unit (秒 / 分).
                display = fmtWait(v);
                unit = '';
            } else {
                display = v >= 100 ? fmt0(v) : fmt1(v);
            }
            return `<div class="kpi ${d.primary ? 'kpi-primary' : ''}">
                <div class="kpi-label">${d.label}</div>
                <div class="kpi-value">${display}${unit ? `<span class="kpi-unit">${unit}</span>` : ''}</div>
            </div>`;
        }).join('');

        $('kpi-title').textContent = `方案 #${detail.id} 指标`;
        $('kpi-title').setAttribute('data-num', '02 /');
        $('kpi-subtitle').textContent =
            `Z₁ ≈ ${fmt0(detail.kpi.capex_net_wan)} 万元 · Z₂ ≈ ${fmt0(detail.z2_hours)} h/天`;
    }

    // ------------------------------------------------------------------
    // Map (Leaflet)
    // ------------------------------------------------------------------
    let map = null;
    let stationLayer = null;
    let demandLayer = null;
    let lineLayer = null;

    function ensureMap(centerLat, centerLon) {
        if (map) return;
        map = L.map('map', { scrollWheelZoom: false, tap: true }).setView([centerLat, centerLon], 12);
        L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '© OpenStreetMap',
            maxZoom: 18,
        }).addTo(map);
        // Tap toggles wheel zoom so mobile users can pinch but desktop scroll doesn't hijack.
        map.on('click', () => map.scrollWheelZoom.enable());
    }

    function renderMap(detail) {
        if (!detail.stations.length) return;
        const lats = detail.stations.map((s) => s.lat).concat(detail.demands.map((d) => d.lat));
        const lons = detail.stations.map((s) => s.lon).concat(detail.demands.map((d) => d.lon));
        const cLat = (Math.min(...lats) + Math.max(...lats)) / 2;
        const cLon = (Math.min(...lons) + Math.max(...lons)) / 2;
        ensureMap(cLat, cLon);

        [stationLayer, demandLayer, lineLayer].forEach((l) => l && map.removeLayer(l));

        // Assignment lines — only short ones, drawn behind everything.
        const stationById = {};
        detail.stations.forEach((s) => { stationById[s.id] = s; });
        const lineSegments = [];
        detail.demands.forEach((d) => {
            const s = stationById[d.assigned];
            if (s) lineSegments.push([[d.lat, d.lon], [s.lat, s.lon]]);
        });
        lineLayer = L.layerGroup(
            lineSegments.map((seg) => L.polyline(seg, {
                color: '#16130f', weight: 1, opacity: 0.25, dashArray: '2,3',
            }))
        ).addTo(map);

        // Demand points — small filled dots, sized by hourly arrival rate (clamped).
        demandLayer = L.layerGroup(detail.demands.map((d) => L.circleMarker([d.lat, d.lon], {
            radius: 2.5 + Math.min(d.lambda_h * 0.25, 3),
            color: '#16130f', fillColor: '#d6391a',
            fillOpacity: 0.8, weight: 0.6, pane: 'markerPane',
        }).bindTooltip(
            `需求点 ${d.id} · λ ${fmt1(d.lambda_h)}/h`,
            { direction: 'top', offset: [0, -4] }
        ))).addTo(map);

        // Stations — pill-shaped divIcons showing pile count. Compact, scannable,
        // never looks like solid bubbles taking over the map.
        stationLayer = L.layerGroup(detail.stations.map((s) => {
            const tag = congestionLabel(s.utilization);
            const congested = s.utilization > 0.85;
            const cls = `station-pill${congested ? ' is-congested' : ''}`;
            const icon = L.divIcon({
                className: 'station-icon-wrap',
                html: `<div class="${cls}">
                         <span class="pill-piles">${s.piles}</span>
                         <span class="pill-label">桩</span>
                       </div>`,
                iconSize: null,
                iconAnchor: [18, 12],
            });
            return L.marker([s.lat, s.lon], { icon, riseOnHover: true })
                .bindTooltip(
                    `<div class="station-tip">
                       <div class="tip-head">站点 ${s.id} · ${s.name || ''}</div>
                       <div class="tip-row"><span>桩数</span><b>${s.piles}</b></div>
                       <div class="tip-row"><span>到达率 λ</span><b>${fmt1(s.lambda_h)} /小时</b></div>
                       <div class="tip-row"><span>平均等待</span><b>${fmtWait(s.wait_min)}</b></div>
                       <div class="tip-row">
                         <span>利用率 ρ</span>
                         <b>${(s.utilization * 100).toFixed(0)}%
                           <span class="status-tag ${tag.cls}">${tag.text}</span>
                         </b>
                       </div>
                     </div>`,
                    { direction: 'top', offset: [0, -10], className: 'station-tooltip' }
                );
        })).addTo(map);

        const bounds = L.latLngBounds(
            detail.stations.map((s) => [s.lat, s.lon])
                .concat(detail.demands.map((d) => [d.lat, d.lon]))
        );
        if (bounds.isValid()) map.fitBounds(bounds.pad(0.08));
        // Force a tile reflow in case the container changed size.
        setTimeout(() => map.invalidateSize(), 0);
    }

    // ------------------------------------------------------------------
    // Pareto chart (Plotly)
    //
    // Important design notes (avoid the "whole chart rescales on filter" bug):
    // - We always plot the FULL solution set; the budget slider just dims
    //   filtered-out points instead of removing them, so the visible footprint
    //   on screen doesn't shrink.
    // - The x/y range is computed once from the full dataset and locked
    //   (autorange: false). Subsequent updates use Plotly.restyle so the
    //   layout — including the locked range — is never touched.
    // ------------------------------------------------------------------
    function computeChartRange() {
        const xs = solutions.map((s) => s.capex_net_wan);
        const ys = solutions.map((s) => s.z2_hours);
        const xmin = Math.min(...xs), xmax = Math.max(...xs);
        const ymin = Math.min(...ys), ymax = Math.max(...ys);
        const xPad = Math.max((xmax - xmin) * 0.05, 1);
        const yPad = Math.max((ymax - ymin) * 0.05, 1);
        chartRange = {
            xmin: xmin - xPad, xmax: xmax + xPad,
            ymin: ymin - yPad, ymax: ymax + yPad,
        };
    }

    function chartMarkerStyle() {
        // Trace 0: every solution; trace 1: the single red star highlight.
        const repIdSet = new Set(reps.map((r) => r.solution_id));
        const visibleSet = new Set(visibleIds);

        const sizes = solutions.map((s) => repIdSet.has(s.id) ? 15 : 9);
        const colors = solutions.map((s) => s.capex_net_wan);
        const opacities = solutions.map((s) => visibleSet.has(s.id) ? 1 : 0.12);
        const lineWidths = solutions.map((s) => repIdSet.has(s.id)
            ? (visibleSet.has(s.id) ? 2 : 1) : 0.4);

        return { sizes, colors, opacities, lineWidths };
    }

    function initChart() {
        computeChartRange();
        const ids = solutions.map((s) => s.id);
        const x = solutions.map((s) => s.capex_net_wan);
        const y = solutions.map((s) => s.z2_hours);
        const m = chartMarkerStyle();

        const points = {
            x, y,
            customdata: ids,
            mode: 'markers',
            type: 'scatter',
            name: '解',
            marker: {
                size: m.sizes,
                color: m.colors,
                colorscale: [
                    [0,   '#16130f'],
                    [0.5, '#6e6552'],
                    [1,   '#e9ff26'],
                ],
                reversescale: false,
                opacity: m.opacities,
                line: { width: m.lineWidths, color: '#16130f' },
                colorbar: {
                    title: { text: '投资', font: { family: 'JetBrains Mono, monospace', size: 10 } },
                    thickness: 6, len: 0.55, outlinewidth: 1, outlinecolor: '#16130f',
                    tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#423b30' },
                },
            },
            hovertemplate: '<b>方案 #%{customdata}</b><br>投资 %{x:,.0f} 万元<br>耗时 %{y:,.0f} h<extra></extra>',
        };

        const highlight = {
            x: [], y: [],
            mode: 'markers',
            type: 'scatter',
            name: '当前',
            marker: { symbol: 'star', size: 22, color: '#e9ff26',
                      line: { width: 2, color: '#16130f' } },
            hoverinfo: 'skip',
            showlegend: false,
        };

        Plotly.newPlot('pareto-chart', [points, highlight], {
            margin: { l: 64, r: 24, t: 14, b: 56 },
            xaxis: {
                title: { text: 'Z₁ · 一次性净投资 (万元)',
                         font: { family: 'JetBrains Mono, monospace', size: 11, color: '#423b30' } },
                gridcolor: '#1a17141a',
                zerolinecolor: '#1a17143a',
                linecolor: '#16130f',
                tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#423b30' },
                autorange: false,
                range: [chartRange.xmin, chartRange.xmax],
                fixedrange: false,
            },
            yaxis: {
                title: { text: 'Z₂ · 系统日总耗时 (h/天)',
                         font: { family: 'JetBrains Mono, monospace', size: 11, color: '#423b30' } },
                gridcolor: '#1a17141a',
                zerolinecolor: '#1a17143a',
                linecolor: '#16130f',
                tickfont: { family: 'JetBrains Mono, monospace', size: 10, color: '#423b30' },
                autorange: false,
                range: [chartRange.ymin, chartRange.ymax],
                fixedrange: false,
            },
            plot_bgcolor: '#f1ece1',
            paper_bgcolor: '#f1ece1',
            dragmode: 'pan',
            font: { family: 'Inter Tight, PingFang SC, sans-serif', size: 12, color: '#16130f' },
        }, {
            responsive: true, displaylogo: false,
            modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d'],
        });

        const chart = $('pareto-chart');
        chart.on('plotly_click', (ev) => {
            const pt = ev.points[0];
            if (pt && pt.curveNumber === 0 && pt.customdata !== undefined) {
                selectSolution(pt.customdata);
            }
        });

        chartInitialized = true;
        updateChartSelection();
    }

    function updateChartFilter() {
        // Re-apply opacity / line widths only — no layout, no range change.
        if (!chartInitialized) return;
        const m = chartMarkerStyle();
        Plotly.restyle('pareto-chart', {
            'marker.opacity': [m.opacities],
            'marker.line.width': [m.lineWidths],
        }, [0]);
    }

    function updateChartSelection() {
        if (!chartInitialized) return;
        const sel = solutions.find((s) => s.id === currentId);
        Plotly.restyle('pareto-chart', {
            x: [sel ? [sel.capex_net_wan] : []],
            y: [sel ? [sel.z2_hours] : []],
        }, [1]);
    }

    // ------------------------------------------------------------------
    // Selection logic
    // ------------------------------------------------------------------
    async function selectSolution(id) {
        currentId = id;
        $('solution-select').value = String(id);
        document.querySelectorAll('.rep-chip').forEach((el) => {
            el.classList.toggle('active', Number(el.dataset.id) === id);
        });
        updateChartSelection();
        $('kpi-grid').classList.add('loading');
        try {
            const res = await fetch(`/api/runs/${RUN_ID}/solution/${id}`);
            if (!res.ok) throw new Error('解详情加载失败');
            const detail = await res.json();
            renderKpi(detail);
            renderMap(detail);
        } catch (e) {
            console.error(e);
        } finally {
            $('kpi-grid').classList.remove('loading');
        }
    }

    function renderSelect() {
        const sel = $('solution-select');
        const opts = visibleIds.map((id) => {
            const s = solutions.find((x) => x.id === id);
            return `<option value="${id}">方案 #${id} · 投资 ${fmt0(s.capex_net_wan)} 万 · 耗时 ${fmt0(s.z2_hours)} h</option>`;
        });
        sel.innerHTML = opts.join('');
        sel.value = String(currentId);
    }

    function renderRepChips() {
        $('rep-chips').innerHTML = reps.map((r) => {
            const sol = solutions.find((x) => x.id === r.solution_id);
            if (!sol) return '';
            return `<button class="rep-chip" data-id="${r.solution_id}" data-code="${r.code}"
                            title="${r.label}方案">
                <span class="chip-code">${r.code}</span>
                <span class="chip-label">${r.label}</span>
                <span class="chip-meta">${fmt0(sol.capex_net_wan)}万 / ${fmt0(sol.z2_hours)}h</span>
            </button>`;
        }).join('');
        $('rep-chips').querySelectorAll('.rep-chip').forEach((btn) => {
            btn.addEventListener('click', () => selectSolution(Number(btn.dataset.id)));
        });
    }

    function applyBudget() {
        const slider = $('budget-slider');
        const min = parseFloat(slider.min);
        const max = parseFloat(slider.max);
        const cur = parseFloat(slider.value);
        visibleIds = solutions.filter((s) => s.capex_net_wan <= cur).map((s) => s.id);
        $('budget-value').textContent = `${fmt0(cur)} 万元`;
        $('budget-count').textContent = `${visibleIds.length} 个方案`;
        $('budget-min').textContent = `${fmt0(min)}`;
        $('budget-max').textContent = `${fmt0(max)}`;

        if (!visibleIds.includes(currentId)) {
            currentId = visibleIds.length ? visibleIds[Math.floor(visibleIds.length / 2)] : null;
        }
        renderSelect();
        updateChartFilter();
        updateChartSelection();
    }

    // ------------------------------------------------------------------
    // Bootstrap
    // ------------------------------------------------------------------
    async function init() {
        const res = await fetch(`/api/runs/${RUN_ID}/solutions`);
        if (!res.ok) {
            root.innerHTML = '<p class="alert alert-error">解集加载失败,请稍后刷新。</p>';
            return;
        }
        const data = await res.json();
        solutions = data.items;
        reps = data.reps;
        if (!solutions.length) {
            root.innerHTML = '<p class="alert alert-warn">该运行没有可用解。</p>';
            return;
        }
        // Sort by capex_net_wan for nicer dropdown ordering
        solutions.sort((a, b) => a.capex_net_wan - b.capex_net_wan);

        const costs = solutions.map((s) => s.capex_net_wan);
        const cmin = Math.floor(Math.min(...costs));
        const cmax = Math.ceil(Math.max(...costs));
        const slider = $('budget-slider');
        slider.min = cmin; slider.max = cmax; slider.value = cmax;
        slider.step = Math.max(1, Math.round((cmax - cmin) / 100));
        slider.addEventListener('input', applyBudget);

        // default = Solution C if reps has it, else median
        const defC = reps.find((r) => r.code === 'C');
        currentId = defC ? defC.solution_id
                         : solutions[Math.floor(solutions.length / 2)].id;

        renderRepChips();
        initChart();
        applyBudget();

        $('solution-select').addEventListener('change', (e) => {
            selectSolution(Number(e.target.value));
        });

        await selectSolution(currentId);
    }

    document.addEventListener('DOMContentLoaded', init);
})();
