(function () {
  function initCycleDiagram() {
    var cycleData = {
      '1': {
        badge: '节点 ① · 微观起点',
        badgeClass: 'oc-viz-badge',
        title: '微观理性：降本增效',
        desc: '在充分竞争的市场中，任何一家企业只要能用更廉价的算力替代昂贵且存在管理摩擦的人类员工，就必须在理性上这么做，否则会被采用 AI 的竞争对手淘汰。'
      },
      '2': {
        badge: '节点 ② · 供给膨胀',
        badgeClass: 'oc-viz-badge',
        title: '不变资本膨胀 & 产出极大丰富',
        desc: '算力、数据中心与大模型属于马克思所说的不变资本。随着不变资本占比飙升，代码、内容、设计、咨询等各类商品与服务的供给能力呈现指数级暴涨。'
      },
      '3': {
        badge: '节点 ③ · 收入萎缩',
        badgeClass: 'oc-viz-badge oc-viz-badge--amber',
        title: '可变资本萎缩 & 劳动者去商品化',
        desc: '用来雇佣人类活劳动的可变资本持续收缩。大量白领面临岗位缩减、降薪或边缘化，普通人作为“劳动力商品”的市场议价权大幅流失。'
      },
      '4': {
        badge: '节点 ④ · 红色断裂处',
        badgeClass: 'oc-viz-badge oc-viz-badge--red',
        title: '消费断层 & 价值实现危机（资本死结）',
        desc: '当失去稳定工资收入的大多数人买不起源源不断生产出来的商品，剩余价值就无法在市场上“惊险地一跃”实现变现，宏观经济由此撞上有效需求枯竭的死结。'
      }
    };

    var nodes = document.querySelectorAll('.oc-viz-card .cycle-node');
    var badge = document.getElementById('cycle-badge');
    var title = document.getElementById('cycle-title');
    var desc = document.getElementById('cycle-desc');
    if (!nodes.length || !badge || !title || !desc) return;

    function selectNode(id) {
      var info = cycleData[id];
      if (!info) return;
      nodes.forEach(function (n) {
        n.classList.toggle('active-node', n.getAttribute('data-node') === id);
      });
      badge.textContent = info.badge;
      badge.className = info.badgeClass;
      title.textContent = info.title;
      desc.textContent = info.desc;
    }

    nodes.forEach(function (node) {
      var id = node.getAttribute('data-node');
      node.addEventListener('click', function () { selectNode(id); });
      node.addEventListener('mouseenter', function () { selectNode(id); });
      node.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectNode(id);
        }
      });
    });
  }

  function initTimelineChart() {
    var yearNotes = {
      '1870': {
        tag: '1870 年 · 工业化早期',
        badgeClass: 'oc-viz-badge',
        text: '欧美主要工业国每周平均工作时长高达 60–65 小时，血汗工厂普遍存在，欧洲空想社会主义与劳工运动风起云涌。'
      },
      '1930': {
        tag: '1930 年 · 凯恩斯预言',
        badgeClass: 'oc-viz-badge oc-viz-badge--amber',
        text: '大萧条阴霾下，凯恩斯发表《我们后代在经济上的可能前景》，推算一百年后人类每周仅需工作 15 小时即可解决经济问题。'
      },
      '1970': {
        tag: '1970 年 · 40 小时平台期',
        badgeClass: 'oc-viz-badge',
        text: '经由工会博弈与福利国家立法，周工时降至约 40 小时；但此后生产力继续狂飙，工时却停止下降，红利被消费扩张与白领官僚体系吸纳。'
      },
      '2000': {
        tag: '2000 年 · 信息革命与“狗屁工作”',
        badgeClass: 'oc-viz-badge',
        text: '互联网与计算机极大提升了办公效率，但金融中介、合规、汇报与流程协调类岗位同步膨胀，人类并未如期迎来闲暇社会。'
      },
      '2026': {
        tag: '2026 年 · 当下节点',
        badgeClass: 'oc-viz-badge oc-viz-badge--red',
        text: '距离凯恩斯的百年之约仅剩四年，AI 将单位生产率推向新高，但周工时仍停留在 40 小时平台期；这一次，连“狗屁工作”本身也面临替代。'
      }
    };

    var points = document.querySelectorAll('.oc-viz-card .year-point');
    var tagEl = document.getElementById('year-note-tag');
    var textEl = document.getElementById('year-note-text');
    if (!points.length || !tagEl || !textEl) return;

    function selectYear(y) {
      var item = yearNotes[y];
      if (!item) return;
      points.forEach(function (pt) {
        pt.classList.toggle('active-year', pt.getAttribute('data-year') === y);
      });
      tagEl.textContent = item.tag;
      tagEl.className = item.badgeClass;
      textEl.textContent = item.text;
    }

    points.forEach(function (pt) {
      var y = pt.getAttribute('data-year');
      pt.addEventListener('mouseenter', function () { selectYear(y); });
      pt.addEventListener('click', function () { selectYear(y); });
      pt.addEventListener('keydown', function (e) {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          selectYear(y);
        }
      });
    });
  }

  function initLayerTabs() {
    var layerData = {
      economic: {
        title: '底座：生产关系与分配制度',
        badge: '经济基础层',
        old: '劳资博弈主导市场分配；人类凭借体力与脑力换取工资收入，工资构成全社会消费与再生产的核心来源。',
        crack: '核心矛盾转向“算力与模型资本所有者 vs. 失去议价权的普通人”；白领去商品化焦虑与宏观有效需求不足并存。',
        future: '算力税、自动化调节税与个人数据分红进入立法博弈；AI 标准化产品趋近免费，而真人提供的情感与高阶陪伴体验奢侈化。'
      },
      political: {
        title: '中层：政治上层建筑与社会契约',
        badge: '政治制度层',
        old: '现代民族国家的财政与治理高度依赖“充分就业 + 个人所得税与消费税”，“保就业、稳增长”是核心契约。',
        crack: '高薪白领萎缩导致个税税基塌陷；少数超级 AI 巨头攫取巨额利润并掌握准基础设施级权力，治理压力空前。',
        future: '各国政府艰难博弈如何向流动算力与超级平台征税，社会契约逐步从“保就业”转向“保分配、兜底线、防撕裂”。'
      },
      moral: {
        title: '顶层：道德与意识形态上层建筑',
        badge: '价值意义层',
        old: '新教工作伦理与优绩主义深度绑定：“努力读书 → 体面工作 → 高薪收入”直接等同于人的社会价值与尊严。',
        crack: 'AI 拆掉“辛勤劳动”与“市场价值”之间的等号，全社会先经历尖锐而普遍的意义危机与自我怀疑。',
        future: '工具理性退潮，非工具价值回归——审美、共情、真实的情感联结、彼此照料与共同体参与重新成为衡量尊严的货币。'
      }
    };

    var tabs = document.querySelectorAll('.oc-viz-layer-tab');
    var titleEl = document.getElementById('layer-title');
    var badgeEl = document.getElementById('layer-badge');
    var oldEl = document.getElementById('layer-old');
    var crackEl = document.getElementById('layer-crack');
    var futureEl = document.getElementById('layer-future');
    if (!tabs.length || !titleEl || !badgeEl || !oldEl || !crackEl || !futureEl) return;

    tabs.forEach(function (tab) {
      tab.addEventListener('click', function () {
        var key = tab.getAttribute('data-layer');
        var d = layerData[key];
        if (!d) return;
        tabs.forEach(function (t) {
          var active = t === tab;
          t.classList.toggle('active', active);
          t.setAttribute('aria-pressed', active ? 'true' : 'false');
        });
        titleEl.textContent = d.title;
        badgeEl.textContent = d.badge;
        oldEl.textContent = d.old;
        crackEl.textContent = d.crack;
        futureEl.textContent = d.future;
      });
    });
  }

  function init() {
    initCycleDiagram();
    initTimelineChart();
    initLayerTabs();
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
