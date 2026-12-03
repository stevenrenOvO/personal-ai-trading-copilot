// Run the shipped script in a minimal DOM with stubbed HTTP; no live server/trades.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');

const html = fs.readFileSync(path.join(__dirname, '../backend/dashboard/static/index.html'), 'utf8');
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1]
  .replace(/\s*\(async function init\(\) \{[\s\S]*?\}\)\(\);\s*$/, '');

function makePage(storage = new Map()) {
  const elements = new Map();
  class Element {
    constructor(id = '', tag = 'div', attrs = '') {
      this.id = id; this.tagName = tag.toUpperCase(); this.value = ''; this.disabled = false;
      this.textContent = ''; this.className = ''; this.attrs = {}; this._html = '';
      this.dataset = {tab: attrs.match(/data-tab="([^"]+)"/)?.[1]};
      const classes = new Set((attrs.match(/class="([^"]+)"/)?.[1] || '').split(' '));
      this.classList = {add: c => classes.add(c), remove: c => classes.delete(c), contains: c => classes.has(c)};
    }
    set innerHTML(value) {
      this._html = value;
      if (this.tagName === 'SELECT' && value.includes('<option')) this.value = value.match(/value="([^"]*)"/)[1];
    }
    get innerHTML() { return this._html; }
    setAttribute(key, value) { this.attrs[key] = value; }
    removeAttribute(key) { delete this.attrs[key]; }
    addEventListener() {}
    prepend(el) { elements.set(el.id, el); }
    click() { return this.onclick?.(); }
    // Rendered children are plain HTML strings here; delegated buttons are not modelled.
    querySelectorAll() { return []; }
    querySelector() { return null; }
    scrollIntoView() {}
  }
  for (const match of html.matchAll(/<(\w+)\b([^>]*\bid="([^"]+)"[^>]*)>/g)) {
    elements.set(match[3], new Element(match[3], match[1], match[2]));
  }
  const tabs = Array.from(html.matchAll(/<button (data-tab="[^"]+"[^>]*)>/g),
    match => new Element('', 'button', match[1]));
  const sections = [...elements.values()].filter(el => el.tagName === 'SECTION');
  const document = {
    hidden:false,
    getElementById:id => elements.get(id),
    createElement:tag => new Element('', tag),
    querySelector:selector => selector === '#tabs button.active' ? tabs.find(el => el.classList.contains('active')) : null,
    querySelectorAll:selector => {
      if (selector === '#tabs button') return tabs;
      if (selector === '.section') return sections;
      if (selector === '.form-row label') return [];
      const prefix = selector.match(/^\[id\^="([^"]+)"\]$/)?.[1];
      return prefix ? [...elements.values()].filter(el => el.id.startsWith(prefix)) : [];
    },
  };
  let responder = () => { throw new Error('Unstubbed HTTP request'); };
  const context = vm.createContext({document, window:{addEventListener() {}}, console,
    sessionStorage:{getItem:key => storage.get(key) || null, setItem:(key, value) => storage.set(key, value), removeItem:key => storage.delete(key)},
    crypto:webcrypto, Uint8Array, AbortController, URLSearchParams, setTimeout, clearTimeout, setInterval() {},
    fetch:(url, opts) => responder(url, opts),
  });
  vm.runInContext(script, context, {filename:'dashboard.js'});
  elements.get('date').value = '20261013';
  return {elements, setFetch:fn => {responder = fn;}, run:code => vm.runInContext(code, context), storage};
}
const response = (data, status = 200) => ({ok:status < 400, status, json:async () => data});
const wrapped = data => response({status:'ok', data});
const deferred = () => { let resolve; const promise = new Promise(r => {resolve = r;}); return {promise, resolve}; };
const flush = () => new Promise(resolve => setImmediate(resolve));
function reviewReply(url, trades = []) {
  if (url === '/trades') return wrapped(trades);
  if (url === '/profile') return wrapped({stats:{}});
  if (url === '/positions') return wrapped({positions:{}});
  return wrapped({findings:[]});
}

async function decision_fields() {
  const page = makePage(); const {elements:e} = page;
  const values = {'pt-qty':'9900', 'dj-code':'000001.sz', 'dj-action':'WAIT', 'dj-date':'2026-09-18', 'dj-qty':'7', 'dj-price':'', 'dj-reason':'等待数据'};
  for (const [id, value] of Object.entries(values)) e.get(id).value = value;
  let submitted;
  page.setFetch((url, opts) => {
    if (opts.method === 'POST') { submitted = JSON.parse(opts.body); return wrapped({trade_id:'test'}); }
    return reviewReply(url);
  });
  await e.get('dj-submit').onclick(); await flush();
  assert.equal(submitted.trade_date, '20260918');
  assert.equal(submitted.quantity, 7);
  assert.equal(submitted.price, null);
  assert.equal(submitted.ts_code, '000001.SZ');
  assert.match(submitted.request_id, /^decision_[a-f0-9]{32}$/);
  assert.match(e.get('dj-result').innerHTML, /2026-09-18/);
}

async function decision_retry() {
  let page = makePage(); let e = page.elements;
  const values = {'dj-code':'000001.SZ', 'dj-action':'WAIT', 'dj-date':'20260918', 'dj-qty':'', 'dj-price':'', 'dj-reason':'先观察'};
  for (const [id, value] of Object.entries(values)) e.get(id).value = value;
  let first;
  page.setFetch((url, opts) => {first = JSON.parse(opts.body); throw new Error('response lost');});
  await e.get('dj-submit').onclick();
  assert.match(e.get('dj-result').innerHTML, /结果尚未确认/);
  assert.equal(e.get('dj-submit').disabled, false);
  // A page reload must retain the same id for an uncertain write.
  page = makePage(page.storage); e = page.elements;
  for (const [id, value] of Object.entries(values)) e.get(id).value = value;
  let second;
  page.setFetch((url, opts) => {
    if (opts.method === 'POST') { second = JSON.parse(opts.body); return wrapped({trade_id:'test'}); }
    return reviewReply(url);
  });
  await e.get('dj-submit').onclick(); await flush();
  assert.equal(first.request_id, second.request_id);
  assert.equal(page.storage.size, 0);
}

async function stale_date() {
  const page = makePage(); const {elements:e} = page;
  const pending = new Map();
  page.setFetch(url => {const item = deferred(); pending.set(url, item); return item.promise;});
  const older = page.run("loadMarket('20261013')");
  e.get('date').value = '20261014';
  const newer = page.run("loadMarket('20261014')");
  for (const [url, item] of pending) if (url.includes('20261014')) item.resolve(wrapped({state:'新日期结果', emotion_cycle:'新阶段'}));
  await newer;
  for (const [url, item] of pending) if (url.includes('20261013')) item.resolve(wrapped({state:'旧日期结果', emotion_cycle:'旧阶段'}));
  await older;
  assert.match(e.get('market-grid').innerHTML, /新日期结果/);
  assert.doesNotMatch(e.get('market-grid').innerHTML, /旧日期结果/);
  assert.match(e.get('emotion-detail').innerHTML, /新阶段/);
  assert.equal(e.get('market').attrs['aria-busy'], 'false');
}

async function audit_failure() {
  const page = makePage(); const {elements:e} = page;
  const trades = Array.from({length:7}, (_, i) => ({trade_id:String(i), ts_code:'000001.SZ', strategy_id:i === 0 ? '<img src=x onerror=alert(1)>' : 'manual'}));
  let inFlight = 0; let maxInFlight = 0; const requests = [];
  page.setFetch(url => {
    if (!url.endsWith('/audit')) return reviewReply(url, trades);
    inFlight++; maxInFlight = Math.max(maxInFlight, inFlight);
    const item = deferred(); requests.push(item);
    return item.promise.finally(() => {inFlight--;});
  });
  const loaded = page.run('loadReview()'); await flush();
  assert.equal(requests.length, 4);
  for (const item of requests.slice()) item.resolve(response({detail:'审计服务失败'}, 503));
  await flush();
  assert.equal(requests.length, 7);
  for (const item of requests.slice(4)) item.resolve(wrapped({findings:[]}));
  await loaded;
  assert.equal(maxInFlight, 4);
  assert.match(e.get('review-audit').innerHTML, /4 条审计未完成/);
  assert.doesNotMatch(e.get('review-audit').innerHTML, /本次审计范围内未发现问题/);
  assert.doesNotMatch(e.get('review-trades').innerHTML, /<img src=x/);
  assert.match(e.get('review-trades').innerHTML, /&lt;img/);
}

async function failure_status() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(() => response({detail:'数据暂不可用'}, 503));
  await page.run("loadMarket('20261013')");
  assert.match(e.get('net-status').textContent, /数据加载失败/);
  assert.match(e.get('market-grid').innerHTML, /数据获取失败/);
  page.setFetch(() => response({status:'degraded', version:'1.1', checks:{history:{status:'warning', message:'历史数据待补齐'},
    ingest:{status:'warning',message:'历史数据正在补齐',progress:{processed:200,total:5000,downloaded:190,failed:10}}}}));
  await page.run('loadSystemStatus()');
  assert.match(e.get('system-label').textContent, /部分数据待完善/);
  assert.match(e.get('system-details').innerHTML, /历史数据待补齐/);
  assert.match(e.get('system-details').innerHTML, /已检查 200\/5000 个代码，已更新 190，失败待重试 10/);
  assert.match(e.get('net-status').textContent, /数据加载失败/);
}

async function date_selection_during_refresh() {
  const page = makePage(); const {elements:e} = page;
  const pending = new Map();
  page.setFetch(url => {const item = deferred(); pending.set(url, item); return item.promise;});
  const loading = page.run('initDates()');
  e.get('date').value = '20261012';
  pending.get('/data/latest').resolve(wrapped({date:'20261013', phase:'盘后'}));
  pending.get('/data/history/dates').resolve(wrapped({dates:['20261012', '20261013']}));
  await loading;
  assert.equal(e.get('date').value, '20261012');
  assert.equal(e.get('pt-date').value, '20261013');
  assert.equal(e.get('dj-date').value, '20261012');
}

async function refresh_waits_for_view() {
  const page = makePage(); const {elements:e} = page;
  const wait = deferred();
  page.setFetch(url => {
    if (url === '/ready') return response({status:'ready', version:'1.1', checks:{}});
    if (url === '/data/latest') return wrapped({date:'20261013'});
    if (url === '/data/history/dates') return wrapped({dates:['20261013']});
    return wait.promise;
  });
  const refresh = e.get('refresh').onclick(); await flush();
  assert.equal(e.get('refresh').disabled, true);
  wait.resolve(wrapped({})); await refresh;
  assert.equal(e.get('refresh').disabled, false);
}

async function unconfirmed_market() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '20261023';
  page.setFetch(url => url.startsWith('/market/')
    ? response({status:'ok', data:{state:'数据准备中', total_count:null, score:50,
        advance_count:null, decline_count:null, flat_count:null, limit_up_count:null,
        limit_down_count:null, confidence:0, recommended_exposure:0.5},
        meta:{source:'tencent', status:'ok', quote_date:'20261022', quote_time:'16:15:00', session_phase:'盘前'}})
    : wrapped({emotion_cycle:'数据不足'}));
  await page.run("loadMarket('20261023')");
  assert.match(e.get('market-scope').innerHTML, /所选日期行情未确认/);
  assert.doesNotMatch(e.get('market-scope').innerHTML, /数据正常/);
  assert.doesNotMatch(e.get('market-grid').innerHTML, /null|undefined|50%|>50<|>0%/);
  assert.match(e.get('market-grid').innerHTML, /待确认\/待确认\/待确认/);
  assert.match(e.get('market-grid').innerHTML, /市场参考仓位<\/div><div class="value ">待确认/);
}

async function health_without_samples() {
  const page = makePage(); const {elements:e} = page;
  const baseline = {strategy_id:'ma_cross', win_rate:0, max_drawdown:0, recent_20_trades:[], recent_50_trades:[]};
  page.setFetch(() => wrapped([baseline]));
  await page.run('loadHealth()');
  assert.match(e.get('health-table').innerHTML, /样本不足/);
  assert.doesNotMatch(e.get('health-table').innerHTML, /0\.0%/);
  page.setFetch(() => wrapped([{...baseline, recent_20_trades:[-1], recent_50_trades:[-1]}]));
  await page.run('loadHealth()');
  assert.match(e.get('health-table').innerHTML, /0\.0%/);
}

async function available_dates() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '';
  page.setFetch(url => {
    if (url === '/data/latest') return wrapped({date:'20261019', current_trading_day:'20261023',
      phase:'盘前', latest_complete_date:'20261019', snapshot_date:'20261022',
      display_reason:'日线补数中，默认查看最近完整日', history_dates:[
        {date:'20261019', complete:true, coverage_ratio:0.99},
        {date:'20261020', complete:false, coverage_ratio:0.02},
        {date:'20261022', complete:false, coverage_ratio:0.01, has_snapshot:true},
      ]});
    if (url === '/data/history/dates') return wrapped({dates:['20261019','20261020','20261022']});
    return wrapped({});
  });
  await page.run('initDates()');
  assert.equal(e.get('date').value, '20261019');
  assert.equal(e.get('pt-date').value, '20261023');
  assert.equal(e.get('bt-end').value, '20261019');
  assert.match(e.get('date').innerHTML, /value="20261020" disabled/);
  assert.doesNotMatch(e.get('date').innerHTML, /value="20261022" disabled/);
  assert.match(e.get('date-description').textContent, /2026-10-19 日线覆盖 99.0% · 仍有少量缺失/);
  assert.equal(e.get('latest-snapshot').hidden, false);
  assert.equal(e.get('date-context').hidden, false, 'shown while a newer snapshot can be opened');
  await e.get('latest-snapshot').onclick();
  assert.equal(e.get('date').value, '20261022');
  assert.match(e.get('date-description').textContent, /日线结构待补齐/);
  assert.equal(e.get('latest-complete').hidden, false);
  await e.get('latest-complete').onclick();
  assert.equal(e.get('date').value, '20261019');
}

async function dashboard_basis() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '20261022';
  page.setFetch(url => {
    if (url.startsWith('/market/')) return response({status:'ok', data:{state:'中性',total_count:5217,
      advance_count:2000,decline_count:3000,limit_up_count:40,limit_down_count:5},
      meta:{quote_date:'20261022', status:'final', source:'tencent'}});
    const data = url.startsWith('/emotion/') ? {emotion_cycle:'旧日发酵',recommended_exposure:0.8}
      : url.startsWith('/sectors') ? [{name:'旧日板块', score:90}]
      : url.startsWith('/board/') ? {grade:'A'}
      : {can_attack:true, total_exposure_cap:0.8, plans:[{name:'旧日机会',tier:'A'}]};
    return response({status:'ok', data, meta:{as_of:'20261019',kind:'historical',status:'ok'}});
  });
  await page.run("loadDashboard('20261022')");
  assert.match(e.get('d-market').innerHTML, /5,217 只/);
  assert.equal(e.get('d-can').textContent, '所选日结构待确认');
  assert.equal(e.get('d-emotion').textContent, '待确认');
  assert.equal(e.get('d-board').textContent, '待确认');
  assert.equal(e.get('d-exposure').textContent, '等待确认');
  assert.doesNotMatch(e.get('d-sectors').innerHTML, /旧日板块/);
  assert.doesNotMatch(e.get('d-opps').innerHTML, /旧日机会/);
  assert.match(e.get('d-can-reason').textContent, /2026-10-19/);
}

async function refresh_new_complete_day() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '';
  let info = {date:'20261019',current_trading_day:'20261023',latest_complete_date:'20261019',
    history_dates:[{date:'20261019',complete:true},{date:'20261022',complete:false}]};
  page.setFetch(url => url === '/data/latest' ? wrapped(info)
    : url === '/data/history/dates' ? wrapped({dates:['20261019','20261022']}) : wrapped({}));
  await page.run('initDates()');
  assert.equal(e.get('date').value, '20261019');
  info = {...info,date:'20261022',latest_complete_date:'20261022',
    history_dates:[{date:'20261019',complete:true},{date:'20261022',complete:true}]};
  await page.run('initDates()');
  assert.equal(e.get('date').value, '20261022');
  e.get('date').value = '20261019';
  await e.get('date').onchange();
  await page.run('initDates()');
  assert.equal(e.get('date').value, '20261019');
}

async function analysis_coverage_labels() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '';
  page.setFetch(url => url === '/data/latest' ? wrapped({date:'20261023',current_trading_day:'20261023',latest_complete_date:'20261023',
    history_dates:[{date:'20261023',complete:true,coverage_ratio:0.998}]}) : wrapped({dates:['20261023']}));
  await page.run('initDates()');
  assert.match(e.get('date').innerHTML, /日线可分析 · 99.8%/);
  assert.equal(e.get('date-description').textContent, '', 'a day with 99.8% coverage needs no banner');
  assert.equal(e.get('date-context').hidden, true);
  assert.doesNotMatch(e.get('date').innerHTML, /日线完整/);
}

async function structured_ai_results() {
  const page = makePage(); const {elements:e} = page;
  e.get('ai-q').value = '最强板块';
  page.setFetch(() => wrapped({answer:'已通过 get_sector_strength 获取数据',tool_calls:['get_sector_strength'],data:[
    {name:'银行<script>alert(1)</script>',date:'20261013',score:82.6,avg_pct_chg:1.25,leader_name:'平安银行',risk:'low'}]}));
  await e.get('ai-ask').onclick();
  const output = e.get('ai-output').innerHTML;
  assert.match(output, /板块强度 · 查询结果/);
  assert.match(output, /平均涨跌幅/);
  assert.match(output, /1.25%/);
  assert.match(output, /平安银行/);
  assert.match(output, /&lt;script&gt;/);
  assert.doesNotMatch(output, /<script>|get_sector_strength/);
  page.setFetch(() => wrapped({tool_calls:['get_market_state'],data:{state:'偏强',total_count:5217,recommended_exposure:0.6}}));
  await e.get('ai-ask').onclick();
  assert.match(e.get('ai-output').innerHTML, /5,217/);
  assert.match(e.get('ai-output').innerHTML, /60.0%/);
}

async function structured_ai_empty_and_stale() {
  const page = makePage(); const {elements:e} = page;
  e.get('ai-q').value = '交易记录';
  page.setFetch(() => wrapped({tool_calls:['get_trade_history'],data:[]}));
  await e.get('ai-ask').onclick();
  assert.match(e.get('ai-output').innerHTML, /暂无匹配记录/);
  page.setFetch(() => wrapped({tool_calls:['get_emotion_state'],data:{date:'20261012',emotion_cycle:'偏弱',basis_note:'日线待确认'}}));
  await e.get('ai-ask').onclick();
  assert.match(e.get('ai-output').innerHTML, /当前结果依据 2026-10-12，仅供历史复盘/);
  page.setFetch(() => wrapped({tool_calls:['get_personal_profile'],data:{stats:{total_trades:0,win_rate:0,profit_factor:0}}}));
  await e.get('ai-ask').onclick();
  assert.match(e.get('ai-output').innerHTML, /样本不足/);
  assert.doesNotMatch(e.get('ai-output').innerHTML, /0.0%/);
}

async function readiness_index_and_demo_labels() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(() => response({status:'ready',version:'1.1',data_mode:'demo',checks:{
    indexes:{status:'ok',message:'20261023 · 3/3 项指数日线已更新'}}}));
  await page.run('loadSystemStatus()');
  assert.equal(e.get('demo-banner').hidden, false);
  assert.match(e.get('system-details').innerHTML, /指数日线/);
  assert.match(e.get('system-details').innerHTML, /3\/3/);
  page.setFetch(() => response({status:'ready',version:'1.1',data_mode:'production',checks:{}}));
  await page.run('loadSystemStatus()');
  assert.equal(e.get('demo-banner').hidden, true);
  assert.equal(e.get('system-status').hidden, true, 'nothing to report when every check is fine');
  page.setFetch(() => response({status:'degraded',version:'1.1',checks:{history:{status:'warning',message:'历史数据待补齐'}}}));
  await page.run('loadSystemStatus()');
  assert.equal(e.get('system-status').hidden, false);
}

async function unknown_ai_trade_permission() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(() => wrapped({basis_date:'20261013',can_trade_today:null,recommended_exposure:null,emotion:'数据不足'}));
  await page.run("loadBriefing('20261013')");
  assert.match(e.get('ai-output').innerHTML, /等待当日确认/);
  assert.doesNotMatch(e.get('ai-output').innerHTML, /danger\">观望/);
  e.get('ai-q').value = '今天能不能做';
  page.setFetch(() => wrapped({tool_calls:['get_market_state'],data:{date:'20261013',score:75,can_attack:null,analysis_basis_date:'20261012'}}));
  await e.get('ai-ask').onclick();
  assert.match(e.get('ai-output').innerHTML, /等待当日确认/);
  assert.match(e.get('ai-output').innerHTML, /交易计划依据日期/);
}

async function personal_profile_save() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(() => response({status:'ok', meta:{source:'default'}, data:{capital:12000, risk_per_trade:0.01,
    max_risk_per_trade:0.02, max_single_weight:0.2, first_entry_min:0.1, first_entry_max:0.15, max_stop_pct:0.08, chase_limit:0.02,
    exposure_caps:{strong:0.5, range:0.5, weak:0.2}, lot_size:100, min_commission:5}}));
  await page.run("loadSettings()");
  assert.match(e.get('rp-view').innerHTML, /当前为默认参数/);
  assert.match(e.get('rp-view').innerHTML, /追高上限/);
  assert.equal(e.get('rp-capital').value, '12000');
  assert.equal(e.get('rp-chase').value, '2');
  e.get('rp-capital').value = '15000'; e.get('rp-chase').value = '3';
  let body;
  page.setFetch((url, opts) => { body = JSON.parse(opts.body); return wrapped({capital:15000, risk_per_trade:0.01,
    max_risk_per_trade:0.02, max_single_weight:0.2, first_entry_min:0.1, first_entry_max:0.15, max_stop_pct:0.08, chase_limit:0.03,
    exposure_caps:{strong:0.5, range:0.5, weak:0.2}, lot_size:100, min_commission:5, updated_at:'2026-11-17T15:00:00'}); });
  await e.get('rp-submit').onclick();
  assert.equal(body.capital, 15000);
  assert.equal(body.chase_limit, 0.03);
  assert.deepEqual(body.exposure_caps, {strong:0.5, range:0.5, weak:0.2});
  assert.match(e.get('rp-view').innerHTML, /已保存的个人参数/);
}

// ---- V1.2.2 execution list / watchlist with holdings / plan ------------------------
const TODAY = {trading_day:'20261118', phase:'盘后', evaluation_day:'20261118', basis_date:'20261118', mode:'next',
  title:'执行单 · 11-19 周四', notice:'', plan_date:'20261118', plan_saved_today:true, setup:false,
  hero:{day_line:'11-19 周四 · 开盘前设好就行，不用盯盘', headline:'要做 2 件事', market_line:'市场偏弱，最多用 2,400 元（20%），还能用 1,170 元',
        holds_line:'其余 1 只持有中，止损单都已设好', basis_line:'依据 2026-11-18 收盘'},
  market:{state:'弱势', regime:'weak', regime_label:'弱势/趋势不明', exposure_cap:0.2},
  account:{capital:12000, cash:10770, exposure:1230, exposure_pct:0.1025, positions:2, room:1170},
  counts:{sell:1, buy:1, watch:3},
  actions:[
    {kind:'sell', level:'danger', ts_code:'000001.SZ', name:'平安银行', title:'卖出 平安银行 000001.SZ', key:'sell:000001.SZ', mark:null,
     headline:'卖出 平安银行', instruction:'开盘后卖掉全部 100 股', sub:'跌破了止损线',
     detail:'离场：有效跌破21日线', next_step:'下一交易日开盘后卖出 100 股', check:false, order:{side:'sell', shares:100}},
    {kind:'buy', level:'ok', ts_code:'600519.SH', name:'贵州茅台', title:'买点 贵州茅台 600519.SH', key:'buy:600519.SH', mark:null,
     headline:'买入 贵州茅台', instruction:'挂限价 1,483.25 元，买 100 股', sub:'开盘高于 1,483.25 就不买 · 买到后止损设 1,385.61',
     detail:'2026-11-18 金叉放量（量比 1.8）；在计划内', next_step:'下一交易日限价 ≤ 1483.25 买入 100 股',
     check:true, order:{side:'buy', limit:1483.25, shares:100, stop:1385.61}},
    {kind:'hold', level:'info', ts_code:'600036.SH', name:'招商银行', title:'持有 招商银行 600036.SH', key:'hold:600036.SH',
     headline:'招商银行', instruction:'止损单设在 40.10', sub:'离止损还有 6%',
     mark:{status:'done', note:''}, detail:'离场线 40.1', next_step:'止损条件单：价格 ≤ 40.1 时卖出 100 股', check:false,
     order:{side:'stop', price:40.1, shares:100}}],
  note:''};
function dailyLoopReply(url) {
  if (url === '/personal/risk-profile') return response({status:'ok', meta:{source:'saved'}, data:{capital:12000, risk_per_trade:0.01,
    max_risk_per_trade:0.02, max_single_weight:0.2, first_entry_min:0.1, first_entry_max:0.15, max_stop_pct:0.08, chase_limit:0.02,
    exposure_caps:{strong:0.5, range:0.5, weak:0.2}, lot_size:100, min_commission:5}});
  if (url === '/personal/today') return wrapped(TODAY);
  if (url === '/personal/account') return wrapped({positions:[{ts_code:'600036.SH', name:'招商银行', shares:100}]});
  if (url === '/personal/watchlist/status') return wrapped({evaluation_day:'20261118', items:[{ts_code:'600036.SH', name:'招商银行',
    entry:'周线符合，等待日线信号', held:true, holding:{cost:43, shares:100, entry_date:'20261113'},
    word:'安全', word_level:'muted', fact:'亏 2.0% · 离止损还有 3%',
    exit:{verdict:'持有', stop:40.1, profit_pct:-0.02}, weekly:{week_close:41.5, ma:40.2, rising:true}, macd:{dif:0.12},
    ma:{ma21:40.5, distance_pct:0.025, suggested_stop:40.1}, conditions:[], basis:{adjusted:true, source:'tencent_qfq',
    fetched_at:'2026-11-18T16:00:00', last_date:'20261118', appended_raw_dates:[], warnings:[]}}]});
  if (url.startsWith('/personal/plan')) return response({status:'ok', meta:{dates:['20261118']}, data:{date:'20261118', revision:2,
    updated_at:'2026-11-18T16:30:00', candidates:[{ts_code:'601318.SH', name:'中国平安', entry_price:56.5, stop_price:54.2,
    shares:null, entry_condition:'回踩21日线企稳'}], holdings:[{ts_code:'600036.SH', action:'离场'}], market_note:'弱势', note:''}});
  if (url.startsWith('/personal/stocks')) return wrapped([{ts_code:'600519.SH', name:'贵州茅台'}]);
  const day = {status:'ok', as_of:'20261118'};
  if (url === '/market/state?date=20261118') return response({status:'ok', meta:day,
    data:{date:'20261118', state:'亢奋', advance_count:4294, decline_count:780}});
  if (url === '/board/environment?date=20261118') return response({status:'ok', meta:day,
    data:{date:'20261118', limit_up_count:151, emotion_cycle:'高潮', leader_height:5, ladder:{max_height:5}}});
  if (url === '/opportunities/plan?date=20261118') return response({status:'ok', meta:{status:'ok', as_of:'20261117'},
    data:{date:'20261117', available:true, can_attack:true, max_new_positions:1, tier_counts:{A:3, B:126, C:4}}});
  throw new Error('Unstubbed ' + url);
}

async function daily_loop_render() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(url => dailyLoopReply(url));
  await page.run("loadDailyLoop()");
  for (let i = 0; i < 6; i++) await flush();
  const wl = e.get('wl-view').innerHTML;
  assert.match(wl, /group-label">持有中/);
  assert.match(wl, /<b>招商银行<\/b><span class="muted">亏 2.0% · 离止损还有 3%<\/span>/);
  assert.match(wl, /chip chip-muted">安全/);
  assert.match(wl, /成本 43.00 · 100 股 · 2026-11-13 买入 · 止损线 40.10/);
  assert.match(wl, /data-wl="sold" data-code="600036.SH">我卖了/);
  assert.match(wl, /data-wl="hold" data-code="600036.SH">修改/);
  assert.match(wl, /修改持仓<\/span><input data-f="cost"[^>]*value="43">/);
  assert.match(wl, /data-f="shares"[^>]*value="100">/);
  assert.match(wl, /data-f="date"[^>]*value="20261113">/);
  assert.doesNotMatch(wl, /观察中/);
  assert.match(e.get('pl-saved').innerHTML, /第 2 版/);
  assert.match(e.get('pl-form').innerHTML, /value="中国平安 601318.SH"/);
  assert.match(e.get('pl-form').innerHTML, /<option selected>离场<\/option>/);
  assert.match(e.get('pl-form').innerHTML, /<label>招商银行<\/label>/);
  assert.doesNotMatch(wl, /<table/);
  assert.match(wl, /class="verdict"><span class="chip chip-warn">历史验证未通过<\/span><span>这套买点挑出的股票，扣除费用后不比随便买好<\/span>/);
}

async function today_render() {
  const page = makePage(); const {elements:e} = page;
  const requested = [];
  page.setFetch(url => { requested.push(url); return dailyLoopReply(url); });
  await page.run("loadAccount()");
  for (let i = 0; i < 5; i++) await flush();
  assert.ok(requested.includes('/personal/today'));
  assert.ok(!requested.includes('/personal/watchlist/status'), 'other panes load only when opened');
  const hero = e.get('td-hero').innerHTML;
  assert.match(hero, /hero-title">要做 2 件事/);
  assert.match(hero, /市场偏弱，最多用 2,400 元/);
  assert.match(hero, /11-19 周四 · 开盘前设好就行/);
  const html = e.get('td-actions').innerHTML;
  assert.ok(html.indexOf('卖出 平安银行') < html.indexOf('买入 贵州茅台'), 'exits first');
  assert.match(html, /todo-main">开盘后卖掉全部 100 股/);
  assert.match(html, /todo-main">挂限价 1,483.25 元，买 100 股/);
  assert.match(html, /chip chip-danger">该卖了/);
  assert.match(html, /chip chip-ok">可以买/);
  assert.equal((html.match(/class="verdict"/g) || []).length, 1, 'only the buy carries the band-rule verdict');
  assert.match(html, /挂限价 1,483.25 元，买 100 股<\/div><div class="verdict"><span class="chip chip-warn">历史验证未通过/);
  assert.match(html, /data-act="bought"/);
  assert.match(html, /data-act="sold"/);
  assert.match(html, /data-act="why">为什么 ▸/);
  assert.doesNotMatch(html, /招商银行/, 'holdings are summarised separately');
  assert.match(e.get('td-holds').innerHTML, /其余 1 只持有中，止损单都已设好/);
  assert.match(e.get('td-holds').innerHTML, /止损单设在 40.10/);
  assert.equal(e.get('td-setup').innerHTML, '');
  const pulse = e.get('td-market').innerHTML;
  assert.match(pulse, /今天的盘面/);
  assert.match(pulse, /依据 2026-11-18 收盘/);
  assert.match(pulse, /data-go="market"><span class="pulse-k">市场 ›<\/span><span class="pulse-v">亢奋<\/span><span class="pulse-s">涨 4,294 \/ 跌 780/);
  assert.match(pulse, /data-go="board">.*151 家.*高潮 · 最高 5 板/);
  assert.match(pulse, /data-go="opportunities">.*待确认.*这天还没有机会结果/, 'a plan for another day is not shown as today');
  const slow = deferred();
  page.setFetch(url => url.startsWith('/opportunities/plan') ? slow.promise : dailyLoopReply(url));
  const reload = page.run("loadToday()");
  for (let i = 0; i < 5; i++) await flush();
  assert.match(e.get('td-market').innerHTML, /151 家/, 'market and limit-up do not wait for opportunities');
  assert.match(e.get('td-market').innerHTML, /计算中…/);
  slow.resolve(dailyLoopReply('/opportunities/plan?date=20261118'));
  await reload;
  assert.doesNotMatch(e.get('td-market').innerHTML, /计算中/);
  page.setFetch(url => wrapped({...TODAY, setup:true, actions:[], hero:{...TODAY.hero, headline:'不用操作', holds_line:''}}));
  await page.run("loadToday()");
  assert.match(e.get('td-setup').innerHTML, /先花 2 分钟设置一下/);
  assert.match(e.get('td-hero').innerHTML, /不用操作/);
  page.setFetch(() => response({status:'error', detail:'服务暂时无法完成请求'}, 500));
  await page.run("loadToday()");
  assert.match(e.get('td-hero').innerHTML, /数据获取失败/);
  // 盘中：每张单子下面一行实时价；跌破止损的持仓提到最前面当作要做的事。
  const live = {quote_time:'13:44:42', age_seconds:20, stale:false, day:'20261119'};
  const urgent = {...TODAY.actions[2], live:{level:'danger', text:'现价 39.80（-6.0%），已跌破止损 40.10',
    hint:'设了止损单应该已经卖出；没设就按规则卖', urgent:true}};
  const buy = {...TODAY.actions[1], live:{level:'warn', text:'现价 1,490.00（+0.5%），高于限价 1,483.25', hint:'不追高，回落到限价以内再买', urgent:false}};
  page.setFetch(url => url === '/personal/today' ? wrapped({...TODAY, live, actions:[urgent, TODAY.actions[0], buy]})
    : url.includes('20261119') ? response({status:'ok', meta:{status:'ok', as_of:'20261119', quote_time:'13:44:42'},
      data:{date:'20261119', state:'强势', advance_count:4215, decline_count:854, limit_up_count:136, broken_count:87}})
    : dailyLoopReply(url));
  await page.run("loadToday()");
  for (let i = 0; i < 5; i++) await flush();
  const acts = e.get('td-actions').innerHTML;
  assert.ok(acts.indexOf('招商银行') < acts.indexOf('平安银行'), 'a broken stop comes first');
  assert.match(acts, /chip chip-danger">该卖了<\/span><\/div><div class="todo-main">止损单设在 40.10/);
  assert.match(acts, /todo-live lv-danger">现价 39.80（-6.0%），已跌破止损 40.10 · 设了止损单应该已经卖出/);
  assert.match(acts, /todo-live lv-warn">现价 1,490.00（\+0.5%），高于限价 1,483.25 · 不追高/);
  assert.match(acts, /data-act="sold">已卖出/);
  assert.equal(e.get('td-holds').innerHTML, '', 'no quiet holdings left');
  assert.match(e.get('td-market').innerHTML, /市场、涨停为盘中实时 13:44:42 · 机会依据 2026-11-18 收盘/);
  assert.match(e.get('td-market').innerHTML, /pulse-v">强势<\/span><span class="pulse-s">涨 4,215 \/ 跌 854/);
  assert.match(e.get('td-market').innerHTML, /炸板 87 家/);
}

async function market_summary_render() {
  const page = makePage(); const {elements:e} = page;
  e.get('date').value = '20261127';
  await page.run("latestDateInfo = {phase:'盘中', snapshot_date:'20261130'}; currentSessionDay = '20261130';"
    + " latestCompleteDate = '20261127'; dateAvailability = {'20261126':{complete:true}, '20261127':{complete:true}};");
  const requested = [];
  page.setFetch(url => {
    requested.push(url);
    if (url === '/market/state?date=20261130') return response({status:'ok', meta:{status:'ok', as_of:'20261130', quote_time:'13:44:42'},
      data:{date:'20261130', state:'强势', advance_count:4215, decline_count:854, flat_count:100, limit_up_count:136, limit_down_count:5, broken_count:87}});
    if (url === '/market/state?date=20261127') return response({status:'ok', meta:{status:'ok', as_of:'20261127'},
      data:{date:'20261127', state:'亢奋', advance_count:5012, decline_count:182, flat_count:13, limit_up_count:433, limit_down_count:1, broken_count:67}});
    throw new Error('Unstubbed ' + url);
  });
  await page.run("loadMarketSummary('20261127')");
  const html = e.get('market-summary').innerHTML;
  assert.deepEqual(requested, ['/market/state?date=20261130', '/market/state?date=20261127'], 'live today vs the last close');
  assert.match(html, /盘中实时 13:44:42（刷新页面更新） · 对比 2026-11-27 收盘/);
  assert.match(html, /hero-title">强势<\/div><div class="hero-market">普涨，炸板偏多，追涨要小心/);
  assert.match(html, /上涨家数<\/span><span class="pulse-v">4,215<\/span><span class="pulse-s">比前一天 <span class="delta-down">-797/);
  assert.match(html, /涨停<\/span><span class="pulse-v">136/);
  assert.match(html, /炸板率<\/span><span class="pulse-v">39%<\/span><span class="pulse-s">比前一天 <span class="delta-up">\+26 个点/);
  // 收盘后看所选日，并和前一个交易日比。
  await page.run("latestDateInfo = {phase:'盘后', snapshot_date:'20261127'};");
  requested.length = 0;
  page.setFetch(url => { requested.push(url); return response({status:'ok', meta:{status:'ok', as_of:url.slice(-8)},
    data:{date:url.slice(-8), state:'震荡', advance_count:2000, decline_count:3000, limit_up_count:50, limit_down_count:20, broken_count:10}}); });
  await page.run("loadMarketSummary('20261127')");
  assert.deepEqual(requested, ['/market/state?date=20261127', '/market/state?date=20261126']);
  assert.match(e.get('market-summary').innerHTML, /2026-11-27 收盘 · 对比 2026-11-26 收盘/);
  assert.match(e.get('market-summary').innerHTML, /多数股票下跌/);
  assert.match(e.get('market-summary').innerHTML, /历史验证未通过<\/span><span>打分对第二天的涨跌没有预测力，只用来看盘面<\/span>/);
}

async function opportunity_rows() {
  const page = makePage(); const {elements:e} = page;
  const mk = (i, tier, type = '连板接力') => ({ts_code:`60000${i}.SH`, name:`股票${i}`, tier, rank:i, score:90 - i, opportunity_type:type,
    board_height:2, role:'龙头候选', sector:'C39计算机、通信和其他电子设备制造业', state:'可执行', reasons:['理由'],
    score_breakdown:{blocks:[{name:'环境', points:17, max_points:20, items:[]}], risk_deduction:5, risk_items:[]}, trigger:[], invalidation:[], position:{}});
  // 4 types, 22 A/B stocks + 1 C: at most 3 per type, at most 10 in all.
  const plans = [...Array.from({length:12}, (_, i) => mk(i, i < 3 ? 'A' : 'B')),
    ...[30, 31, 32, 33, 34].map(i => mk(i, 'B', '首板')), mk(40, 'B', '弱转强'), mk(41, 'B', '弱转强'),
    ...[50, 51, 52].map(i => mk(i, 'B', '分歧转一致')), mk(20, 'C')];
  page.setFetch(url => url === '/personal/watchlist/status'
    ? wrapped({items:[{ts_code:'600000.SH', name:'股票0', word:'等待', fact:'趋势不对，先不看'}]})
    : response({status:'ok', meta:{status:'ok', as_of:'20261127'}, data:{date:'20261127', stage:'高潮', can_attack:true,
    max_new_positions:1, total_exposure_cap:0.5, tier_counts:{A:3, B:9, C:1}, attack_note:'可进攻', plans}}));
  e.get('date').value = '20261127';
  await page.run("loadOpps('20261127')");
  for (let i = 0; i < 3; i++) await flush();
  const scope = e.get('opps-scope').innerHTML, grid = e.get('opps-grid').innerHTML;
  assert.match(scope, /hero-title">可以进攻<\/div><div class="hero-market">情绪阶段「高潮」 · 最多新开 1 只 · 总仓位上限 50%/);
  assert.match(scope, /A 级 3 只 · B 级 9 只 · C 级 1 只/);
  assert.equal((grid.match(/data-opp="top:/g) || []).length, 10, 'at most 10 in all');
  assert.match(grid, /group-label">连板接力（12 只里最靠前的 3 只）/);
  assert.match(grid, /group-label">首板（5 只里最靠前的 3 只）/);
  assert.match(grid, /group-label">弱转强<\/div>/);
  assert.match(grid, /group-label">分歧转一致（3 只里最靠前的 2 只）/, 'the worst-ranked of the 11 drops out');
  assert.doesNotMatch(grid, /股票3<\/b>|股票52<\/b>|股票20<\/b>/);
  assert.match(grid, /其余 13 只没有列出（含 C 级 1 只）/);
  assert.doesNotMatch(grid, /显示全部/);
  assert.match(grid, /<b>股票0<\/b><span class="muted">连板接力 · 2 板 · 龙头候选 · 计算机、通信和其他电子设备制造业 · 可执行/);
  assert.match(grid, /chip chip-ok">A 级/);
  assert.doesNotMatch(grid, /排序分拆解/, 'details render only when a row is opened');
  assert.match(grid, /<span class="mine">我的股票 · 波段规则：等待（趋势不对，先不看）<\/span>/);
  assert.match(scope, /历史验证未通过<\/span><span>A\/B\/C 级次日买入，扣除费用后平均亏损，也不如随便买<\/span>/);
  assert.equal((grid.match(/class="mine"/g) || []).length, 1, 'only stocks in my list are marked');
  assert.match(scope, /two-ways"><b>短线涨停接力<\/b>，和「我的股票」的波段规则是两套方法，结论可能相反。/);
}

async function pretrade_render() {
  const page = makePage(); const {elements:e} = page;
  let requested;
  e.get('pc-code').value = ' 贵州茅台 '; e.get('pc-stop').value = '1385.61'; e.get('pc-risk').value = '0.015';
  page.setFetch(url => { requested = url; return wrapped({ts_code:'600519.SH', name:'贵州茅台', verdict:'不通过',
    inputs:{entry_price:1483.25, stop_price:1385.61, entry_source:'下一交易日限价：20261118 收盘价 + 追高上限 2%', stop_source:'手动填写'},
    market:{state:'弱势', source:'收盘全市场行情快照', date:'20261118'},
    checks:[{label:'仓位', level:'fail', detail:'一手（100 股）就违反：单票上限 20%'}],
    status:{conditions:[], basis:null}, note:'检查只说明是否符合你自己的规则，不构成买卖建议；是否下单由你决定。'}); });
  await e.get('pc-submit').onclick();
  assert.equal(requested, '/personal/pretrade?ts_code=%E8%B4%B5%E5%B7%9E%E8%8C%85%E5%8F%B0&stop=1385.61&risk_pct=0.015');
  assert.match(e.get('pc-result').innerHTML, /class="big danger">不通过/);
  assert.match(e.get('pc-result').innerHTML, /贵州茅台 600519.SH：买入价 1483.25（下一交易日限价/);
  assert.match(e.get('pc-result').innerHTML, /不构成买卖建议/);
}

async function plan_submit() {
  const page = makePage(); const {elements:e} = page;
  page.setFetch(url => dailyLoopReply(url));
  await page.run("renderPlanForm(null)");
  for (const field of ['code', 'entry', 'stop', 'shares', 'cond']) {
    for (let i = 0; i < 3; i++) { const id = `pl-c${i}-${field}`; e.set(id, Object.assign(page.run(`document.createElement('input')`), {id, value:''})); }
  }
  e.get('pl-date').value = '20261118';
  e.get('pl-c0-code').value = '中国平安'; e.get('pl-c0-entry').value = '56.5'; e.get('pl-c0-stop').value = '54.2';
  e.get('pl-c0-cond').value = '回踩21日线企稳';
  e.get('pl-market').value = '弱势'; e.get('pl-note').value = '';
  let body;
  page.setFetch((url, opts) => {
    if (opts && opts.method === 'POST') { body = JSON.parse(opts.body); return wrapped({date:'20261118', revision:1}); }
    return dailyLoopReply(url);
  });
  await e.get('pl-submit').onclick();
  assert.deepEqual(body.candidates, [{ts_code:'中国平安', entry_condition:'回踩21日线企稳', entry_price:56.5, stop_price:54.2}]);
  assert.match(e.get('pl-result').innerHTML, /已保存 2026-11-18 计划（第 1 版），已加入执行单/);
}

async function watchlist_add_by_name() {
  const page = makePage(); const {elements:e} = page;
  let body;
  page.setFetch((url, opts) => {
    if (opts && opts.method === 'POST') { body = JSON.parse(opts.body); return wrapped({ts_code:'600519.SH', name:'贵州茅台'}); }
    return dailyLoopReply(url);
  });
  e.get('wl-code').value = ' 茅台 ';
  await e.get('wl-add').onclick();
  assert.deepEqual(body, {ts_code:'茅台'});
  assert.match(e.get('wl-result').innerHTML, /已添加 贵州茅台 600519.SH/);
  page.setFetch(() => response({status:'error', detail:'「平安」匹配到多只：平安银行（000001.SZ）、中国平安（601318.SH），请选具体的一只'}, 400));
  e.get('wl-code').value = '平安';
  await e.get('wl-add').onclick();
  assert.match(e.get('wl-result').innerHTML, /匹配到多只/);
}

async function compact_date_face() {
  const page = makePage(); const {elements:e} = page;
  page.run("dateAvailability['20261117'] = {complete:true}");
  e.get('date').value = '20261117';
  page.run("updateDateFace()");
  assert.equal(e.get('date-face').textContent, '11-17 周二');
  assert.equal(e.get('date-dot').className, 'date-dot ok');
  e.get('date').value = '20261118';
  page.run("updateDateFace()");
  assert.equal(e.get('date-face').textContent, '11-18 周三');
  assert.equal(e.get('date-dot').className, 'date-dot warn');
}

const scenarios = {decision_fields, decision_retry, stale_date, audit_failure, failure_status, date_selection_during_refresh, refresh_waits_for_view, unconfirmed_market, health_without_samples, available_dates, dashboard_basis, refresh_new_complete_day, analysis_coverage_labels, structured_ai_results, structured_ai_empty_and_stale, readiness_index_and_demo_labels, unknown_ai_trade_permission, personal_profile_save,
  daily_loop_render, pretrade_render, plan_submit, today_render, watchlist_add_by_name, compact_date_face,
  market_summary_render, opportunity_rows};
const scenario = scenarios[process.argv[2]];
if (!scenario) throw new Error('Unknown frontend scenario');
scenario().then(() => process.stdout.write('ok\n')).catch(err => {console.error(err); process.exitCode = 1;});
