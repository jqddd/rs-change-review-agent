/* Read-only replay of exported evidence. No network/API/algorithm execution. */
(() => {
  'use strict';
  const data = window.REPLAY_DATA;
  const $ = id => document.getElementById(id);
  if (!data || !Array.isArray(data.cases) || !data.cases.length) {
    $('main').textContent = '尚未生成回放数据。请运行 scripts/run_test_replay.py，或先运行 scripts/build_test_replay.py。';
    return;
  }
  let selected = data.cases.find(c => c.id === location.hash.slice(1)) || data.cases[0];
  let filter = 'all', tab = 'chat', visibleSteps = Infinity;
  const fmt = value => JSON.stringify(value, null, 2);
  const el = (tag, cls, text) => { const node = document.createElement(tag); if (cls) node.className = cls; if (text !== undefined) node.textContent = text; return node; };
  const escape = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const inline = s => escape(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  function markdown(text) {
    const container = el('div'); let list = null, code = null;
    for (const line of String(text).split('\n')) {
      if (line.trim().startsWith('```')) { if (code) code = null; else {code = el('pre'); container.append(code);} list = null; continue; }
      if (code) {code.textContent += line + '\n'; continue;}
      if (!line.trim()) {list = null; continue;}
      const match = line.match(/^\s*(?:[-*]|\d+[.、])\s+(.+)/);
      if (match) { if (!list) {list = el('ul'); container.append(list);} const li = el('li'); li.innerHTML = inline(match[1]); list.append(li); continue; }
      list = null;
      const heading = line.match(/^#{1,4}\s+(.+)/);
      const p = el(heading ? 'h3' : 'p'); p.innerHTML = inline(heading ? heading[1] : line); container.append(p);
    }
    return container;
  }
  function details(title, value, open=false) {
    const box = el('details'); box.open = open; box.append(el('summary', '', title), el('pre', '', typeof value === 'string' ? value : fmt(value))); return box;
  }
  function status(c) {
    if (!c.strict_passed) return ['检查未通过', 'refusal'];
    return c.successful_tool_calls ? ['执行通过', ''] : ['拒绝符合预期', 'refusal'];
  }
  function renderList() {
    const query = $('search').value.trim().toLowerCase(), group = $('group').value;
    const cases = data.cases.filter(c => (!group || c.group === group) && (filter === 'all' || (filter === 'refusal' ? !c.successful_tool_calls : c.successful_tool_calls)) && `${c.title} ${c.algorithm} ${c.id} ${c.question}`.toLowerCase().includes(query));
    $('case-count').textContent = `${cases.length} / ${data.cases.length}`;
    $('case-list').replaceChildren();
    if (!cases.length) $('case-list').append(el('p', 'empty', '没有匹配的用例，请调整关键词或筛选条件。'));
    for (const c of cases) {
      const btn = el('button', 'case-item' + (c.id === selected.id ? ' selected' : ''));
      btn.setAttribute('aria-current', c.id === selected.id ? 'true' : 'false');
      const copy = el('span', 'case-copy'); copy.append(el('strong', '', c.title), el('small', '', `${c.algorithm} · ${c.successful_tool_calls ? `${c.successful_tool_calls} 次调用` : '未调用工具'}`));
      btn.append(el('span', 'case-number', String(c.number).padStart(2,'0')), copy, el('span', 'mini-status' + (!c.successful_tool_calls ? ' refusal' : ''), c.strict_passed ? '✓' : '!'));
      btn.onclick = () => select(c); $('case-list').append(btn);
    }
  }
  function gallery(items, parent, max=Infinity) {
    const images = items.filter(x => x.preview_url || (x.url && /\.(png|jpe?g)$/i.test(x.url))).slice(0,max);
    if (!images.length) return;
    const names = {image_before:'T1 · 变化前影像', image_after:'T2 · 变化后影像', mask_viz:'变化 Mask · 彩色预览', mask_label:'变化 Mask · 原始标签', semantic_before:'T1 变化区语义', semantic_after:'T2 变化区语义', valid_mask:'有效区域'};
    const grid = el('div','gallery');
    for (const item of images) {
      const figure = el('figure'), img = el('img'); img.src = item.preview_url || item.url; img.alt = item.label || names[item.kind] || item.kind; img.loading='lazy'; img.tabIndex=0;
      const enlarge = () => { $('large-image').src=img.src; $('large-image').alt=img.alt; $('large-image-caption').textContent=img.alt+(item.preview_note?' · '+item.preview_note:''); $('image-dialog').showModal(); };
      img.onclick=enlarge; img.onkeydown = e => {if(e.key==='Enter') enlarge();};
      const caption=el('figcaption');caption.append(el('strong','',img.alt));
      if(item.raster)caption.append(el('span','image-info',`${item.raster.width} × ${item.raster.height} · ${item.raster.bands} 波段 · ${item.raster.dtype}`));
      if(item.preview_note)caption.append(el('span','image-note',item.preview_note));
      if(item.preview_legend?.length){const legend=el('span','preview-legend');for(const part of item.preview_legend){const tag=el('span'),swatch=el('i');swatch.style.backgroundColor=part.color;tag.append(swatch,document.createTextNode(part.label));legend.append(tag);}caption.append(legend);}
      figure.append(img,caption);grid.append(figure);
    }
    parent.append(grid);
  }
  function message(label, avatar, kind, content) {
    const row=el('article','message'), body=el('div');
    row.append(el('span','avatar '+kind,avatar), body); body.append(el('div','message-label',label),content); return row;
  }
  function renderChat() {
    const c=selected, root=$('conversation'); root.replaceChildren();
    root.append(message('用户问题','你','',el('div','question-bubble',c.question)));
    const primaryInputs=c.inputs.filter(x=>x.kind==='image_before'||x.kind==='image_after');
    if(primaryInputs.length){
      const inputCard=el('div','tool-card');inputCard.append(el('p','tool-summary',c.input_origin==='current_test_definition'?'测试提供的图像 · 从问题完全匹配的当前测试定义恢复；本例拒绝执行，工具没有读取这些图像。':'实际输入图像 · 从工具参数或分析清单中读取。下方预览仅用于展示，不修改算法输入。'));
      gallery(primaryInputs,inputCard);
      for(const input of primaryInputs)if(input.point_preview)gallery([input.point_preview],inputCard);
      root.append(message('任务输入','图','',inputCard));
    } else if(c.inputs.some(x=>x.kind==='input_data')) {
      root.append(message('任务输入','数','',el('div','empty',c.group==='产品与时序'?'本例输入为日期、光谱数值和质量标记组成的点时序，没有原始输入图片。可在“输入与结果文件”查看实际数据文件。':'本例输入为三维点云等数值数据，没有二维原始输入图片。可在“输入与结果文件”查看实际数据文件。')));
    }
    const steps = c.calls.length + 1;
    c.calls.forEach((call, index) => {
      if (index >= visibleSteps) return;
      const card=el('div','tool-card'), heading=el('div','tool-heading');
      heading.append(el('strong','',call.tool),el('span','badge'+(call.state==='SUCCESS'?'':' refusal'),call.state==='SUCCESS'?'调用成功':call.state || '未成功')); card.append(heading);
      const result=call.result;
      if (result) {
        card.append(el('p','tool-summary',result.summary || '工具已返回结构化结果。'));
        const chips=el('div','tool-chips'), metrics=result.diagnostics || {};
        const add=(label,value)=>{const chip=el('span','tool-chip');chip.append(el('b','',label),document.createTextNode(value));chips.append(chip);};
        if (Number.isFinite(metrics.changed_pixels)) add('变化像素',metrics.changed_pixels.toLocaleString('zh-CN'));
        if (Number.isFinite(metrics.changed_fraction)) add('变化占比',(metrics.changed_fraction*100).toFixed(2)+'%');
        if (Number.isFinite(result.elapsed_seconds)) add('工具耗时',result.elapsed_seconds.toFixed(2)+' s');
        if(result.provenance?.device) add('设备',result.provenance.device);
        if(chips.childNodes.length) card.append(chips);
      }
      if(call.error) card.append(el('p','tool-summary',typeof call.error==='string'?call.error:fmt(call.error)));
      card.append(details('调用参数 · 实际传入工具',call.arguments || {},true));
      card.append(details('完整工具返回',result || {error:call.error,state:call.state}));
      if(index===0) {
        const preview=c.artifacts.find(x=>x.kind==='mask_viz');
        if(preview)gallery([preview],card);
      }
      root.append(message(`MCP 工具调用 ${index+1}`,'MCP','tool',card));
    });
    if(visibleSteps > c.calls.length) {
      const answer=el('div','answer'); answer.append(markdown(c.response || '原记录未保存最终回答。')); root.append(message('Change-Agent · 最终回答','A','agent',answer));
    }
    $('step-info').textContent = visibleSteps===Infinity ? (c.calls.length ? `完整展示 ${c.calls.length} 次工具尝试与最终回答` : '本例按能力边界拒绝，未调用检测工具') : `分步回放 · 已展示 ${Math.min(visibleSteps,steps)} / ${steps} 步`;
    $('next-step').hidden = visibleSteps===Infinity;
    $('next-step').disabled=visibleSteps>=steps;
    $('show-all').hidden=visibleSteps===Infinity;
    $('replay').hidden=visibleSteps!==Infinity;
  }
  function renderFiles() {
    const root=$('panel-files'); root.replaceChildren();
    const note=el('p','source-card','图片可点击放大。TIFF 输入已生成浏览器可见的展示副本；SAR、光谱波段和概率产品均标注显示方式，原始输入未修改。原始 0/1 标签 PNG 可能接近黑色，观察结果时优先看彩色预览。'); root.append(note);
    if(selected.input_origin==='current_test_definition')root.append(el('p','source-card','本例没有执行工具。这里的输入来自与原问题完全匹配的当前测试定义，用于展示当时任务的输入条件，不是一次新增的算法执行。'));
    for(const [heading,items] of [['输入文件',selected.inputs],['工具生成的结果文件',selected.artifacts]]) {
      root.append(el('h3','files-heading',heading)); gallery(items,root);
      if(heading==='输入文件'){
        for(const input of items){
          if(input.point_preview)gallery([input.point_preview],root);
          if(input.band_previews?.length){const box=el('details','band-details');box.append(el('summary','',`${input.label || input.kind} · 展开全部 ${input.band_previews.length} 个波段`));gallery(input.band_previews,box);root.append(box);}
          if(input.preview_error)root.append(el('p','empty','预览未生成：'+input.path+'；'+input.preview_error));
        }
        if(items.some(x=>x.kind==='input_data')&&!items.some(x=>x.preview_url||/\.(png|jpe?g)$/i.test(x.url||'')))root.append(el('p','empty','这些输入是点时序或点云数值文件，本身没有二维图像；页面保留数据文件和清单，不将它们冒充照片。'));
      }
      if(!items.length){root.append(el('p','empty',heading==='输入文件'?'本例没有实际调用工具，记录中没有可导出的工具输入文件；具体缺项见完整回答。':'本例没有生成算法产物。'));continue;}
      const list=el('div','file-list');
      for(const item of items){const row=el('div','file-row'),info=el('div');info.append(el('strong','',item.label || item.kind),el('p','',item.path));row.append(info);
        if(item.url){const a=el('a','','查看 / 下载');a.href=item.url;a.target='_blank';a.rel='noopener';row.append(a);}else row.append(el('small','','原格式未打包'));list.append(row);}
      root.append(list);
    }
  }
  function renderRaw() {
    const root=$('panel-raw'); root.replaceChildren();
    const source=el('div','source-card'); source.append(el('p','','原始记录：'+selected.record_path),el('p','',`来源运行：${selected.record_run}；${selected.reused_checkpoint?'本轮校验并复用了先前通过的记录':'本轮实际执行记录'}。`),el('p','','以下为保存的用户、Agent 协议输出与工具返回。不包含未保存的内部推理，也不是重新生成的对话。'));
    if(selected.record_url){const a=el('a','','下载原始 agent_result.json');a.href=selected.record_url;a.download=selected.id+'-agent_result.json';source.append(a);}root.append(source);
    selected.history.forEach((msg,index)=>{const box=details(`${index+1} · ${{user:'用户',assistant:'Agent',system:'工具返回'}[msg.role] || msg.role}`,msg.content,index===0);box.className='raw-entry';root.append(box);});
  }
  function setTab(value) {
    tab=value;
    document.querySelectorAll('[data-tab]').forEach(btn=>btn.setAttribute('aria-selected',String(btn.dataset.tab===value)));
    for(const name of ['chat','files','raw']) $('panel-'+name).hidden=name!==value;
  }
  function select(c) {
    selected=c;visibleSteps=Infinity;history.replaceState(null,'','#'+c.id);
    $('case-title').textContent=c.title; $('case-group').textContent=c.group+' / '+c.id;
    const [label,cls]=status(c),meta=$('case-meta');meta.replaceChildren(el('span','badge '+cls,label),el('span','',c.algorithm),el('span','',c.reused_checkpoint?'已校验复用记录':'实际执行记录'));
    $('file-count').textContent=c.inputs.length+c.artifacts.length;
    $('record-source').textContent='来源运行：'+c.record_run;
    $('previous').disabled=c.number===1;$('next-case').disabled=c.number===data.cases.length;
    renderList();renderChat();renderFiles();renderRaw();setTab(tab);
  }
  function downloadCase(){
    const c=selected;
    const lines=[`# ${c.title}`,'',`来源：${c.record_path}`,'','## 用户问题','',c.question,''];
    c.calls.forEach((call,i)=>lines.push(`## 工具调用 ${i+1} ${call.tool}`,`状态：${call.state}`,'','### 参数','```json',fmt(call.arguments),'```','### 工具返回','```json',fmt(call.result||{error:call.error}),'```',''));
    lines.push('## Change-Agent 最终回答','',c.response,'','说明：已有开发验收记录回放，不代表真实场景精度验证。');
    const url=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/markdown;charset=utf-8'})),a=el('a');a.href=url;a.download=c.id+'-完整问答.md';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  }
  $('model').textContent=data.model;
  $('total-cases').textContent=data.cases.length;
  $('passed').textContent=data.cases.filter(c=>c.strict_passed).length+' / '+data.cases.length;
  $('tool-count').textContent=data.services.length+' / '+(data.coverage.tools?.length || new Set(data.cases.flatMap(c=>c.calls.map(x=>x.tool))).size);
  $('artifact-count').textContent=data.coverage.verified_artifacts || '—';
  for(const group of new Set(data.cases.map(c=>c.group))){const option=el('option','',group);option.value=group;$('group').append(option);}
  $('search').oninput=renderList;$('group').onchange=renderList;
  document.querySelectorAll('[data-filter]').forEach(btn=>btn.onclick=()=>{filter=btn.dataset.filter;document.querySelectorAll('[data-filter]').forEach(x=>x.classList.toggle('active',x===btn));renderList();});
  document.querySelectorAll('[data-tab]').forEach(btn=>btn.onclick=()=>setTab(btn.dataset.tab));
  $('replay').onclick=()=>{visibleSteps=0;renderChat();};$('next-step').onclick=()=>{visibleSteps++;renderChat();};$('show-all').onclick=()=>{visibleSteps=Infinity;renderChat();};
  $('previous').onclick=()=>select(data.cases[selected.number-2]);$('next-case').onclick=()=>select(data.cases[selected.number]);$('export').onclick=downloadCase;
  $('close-image').onclick=()=>$('image-dialog').close();$('image-dialog').onclick=e=>{if(e.target===$('image-dialog'))$('image-dialog').close();};
  window.addEventListener('hashchange',()=>{const c=data.cases.find(c=>c.id===location.hash.slice(1));if(c)select(c);});
  select(selected);
})();
