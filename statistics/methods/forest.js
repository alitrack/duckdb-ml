// One complete subgroup_forest result per SVG. No document attachment required.
function forestSVG(input) {
  const requireRow = ok => { if (!ok) throw Error('Invalid or mixed subgroup rows') }
  const count = n => Number.isSafeInteger(n) && n >= 0
  const prob = p => Number.isFinite(p) && p >= 0 && p <= 1
  const text = s => typeof s === 'string' && s.trim() && !/[\x00-\x1f\ud800-\udfff]/u.test(s)
  requireRow(Array.isArray(input) && input.length >= 3)
  const rows = [...input].sort((a,b) => a.row_id-b.row_id)
  const top = rows[0]
  const countsModel = ['poisson','quasipoisson'].includes(top.method)
  const linear = top.method==='gaussian'
  const value = r => linear ? r.beta : r.ratio
  const valid = ['empty','empty_level','constant_exposure','no_outcome_variation','fit_failed']
  requireRow(text(top.modifier) && count(top.excluded) &&
    (countsModel ? top.measure==='MR' : linear ? top.measure==='Beta' : top.method==='logit' ? top.measure==='OR' : ['efron','breslow'].includes(top.method) && top.measure==='HR'))
  requireRow(top.interaction_status==='ok' ? prob(top.interaction_p) :
    valid.includes(top.interaction_status) && top.interaction_p===null)
  const labels = new Set()
  let extent = linear ? 0 : 1
  rows.forEach((r,i) => {
    requireRow(r.row_id===i && (i ? text(r.category) : r.category===null))
    requireRow(!labels.has(r.category) && count(r.n) && (linear ? r.events===null && r.ratio===null : count(r.events) && (countsModel || r.events<=r.n)))
    labels.add(r.category)
    for (const k of ['modifier','method','measure','excluded','interaction_status','interaction_p'])
      requireRow(r[k]===top[k])
    const values = [r.lower95,value(r),r.upper95]
    if (r.status==='ok') {
      requireRow(r.n>0 && prob(r.p) && values.every(x => Number.isFinite(x) && (linear || x>0))
        && r.lower95<=value(r) && value(r)<=r.upper95)
      extent = linear ? Math.max(extent,-r.lower95,r.upper95) : Math.max(extent, -Math.log2(r.lower95), Math.log2(r.upper95))
    } else requireRow(valid.includes(r.status) && [...values,r.p].every(x => x===null))
  })
  for (const key of (linear ? ['n'] : ['n','events'])) requireRow(rows.slice(1).reduce((a,r)=>a+r[key],0)===top[key])

  const ns = 'http://www.w3.org/2000/svg'
  const svg = document.createElementNS(ns,'svg')
  const ink = '#16334b', teal = '#00786f', gray = '#486379'
  function add(tag,attrs,content) {
    const el = document.createElementNS(ns,tag)
    for (const [k,v] of Object.entries(attrs)) el.setAttribute(k,v)
    if (content!==undefined) el.textContent=content
    svg.append(el)
    return el
  }
  const label = (x,y,str,attrs={}) => add('text',{x,y,fill:ink,...attrs},str)
  const pval = p => p<0.001 ? '<0.001' : p.toFixed(3)
  const fmt = n => (n!==0 && Math.abs(n)<0.01) || Math.abs(n)>=1000 ? n.toExponential(2) : n.toFixed(2)
  const effect = r => r.status==='ok' ? `${fmt(value(r))}  (${fmt(r.lower95)} – ${fmt(r.upper95)})` : r.status
  const counts = r => linear ? String(r.n) : `${r.events} / ${r.n}`
  const title = `${top.modifier}  ·  ${countsModel ? top.method : linear ? 'Gaussian' : top.method==='logit' ? 'Logistic' : 'Cox / '+top.method}`
  const context = document.createElement('canvas').getContext('2d')
  context.font='bold 16px sans-serif'
  const size = str => Math.ceil(context.measureText(str).width)+48
  const column = fn => rows.reduce((w,r)=>Math.max(w,size(fn(r))),160)
  const countX = column(r=>r.category ?? 'Overall')
  const mid = countX+column(counts)+210
  const estX = mid+220, pX = estX+column(effect)
  const width = Math.max(pX+110,Math.ceil(size(title)*1.5)+360)
  const bottom = 108+rows.length*44, height = bottom+86
  for (const [key,v] of Object.entries({width,height,viewBox:`0 0 ${width} ${height}`,
    'font-family':'sans-serif','font-size':15,role:'img','white-space':'pre'})) svg.setAttribute(key,v)
  add('title',{},title)
  add('rect',{width,height,fill:'white'})
  label(24,38,title,{'font-size':22,'font-weight':700})
  label(width-24,38,'Interaction P  '+(top.interaction_status==='ok' ? pval(top.interaction_p) : top.interaction_status),
    {class:'interaction','text-anchor':'end',fill:teal,'font-weight':700})
  add('rect',{x:0,y:62,width,height:42,fill:ink})
  for (const [x,str] of [[24,'Subgroup'],[countX,linear ? 'N' : countsModel ? 'Count / N' : 'Events / N'],[mid-43,linear ? 'Linear scale' : 'Log scale'],[estX,top.measure+' (95% CI)'],[pX,'P']])
    label(x,89,str,{fill:'white','font-weight':700})
  rows.forEach((r,i)=>{
    if (!(i%2)) add('rect',{y:108+i*44,width,height:44,fill:i ? '#f2f6f9' : '#e2f4ef'})
  })
  const span = linear ? extent || 1 : Math.ceil(extent)
  const x = v => mid+160*((linear ? v : Math.log2(v))/span)
  add('line',{class:'reference',x1:mid,x2:mid,y1:104,y2:bottom,stroke:gray,'stroke-dasharray':'4 4'})
  rows.forEach((r,i)=>{
    const y=130+44*i, color=i ? teal : ink
    label(24,y+5,r.category ?? 'Overall',{'font-weight':i ? 400 : 700})
    label(countX,y+5,counts(r))
    label(estX,y+5,effect(r),{fill:r.status==='ok' ? ink : '#91441b'})
    if (r.status!=='ok') return
    label(pX,y+5,pval(r.p))
    add('line',{x1:x(r.lower95),x2:x(r.upper95),y1:y,y2:y,stroke:color,'stroke-width':2.5,'stroke-linecap':'round'})
    add('circle',{class:'estimate','data-row':i,cx:x(value(r)),cy:y,r:i ? 5 : 7,fill:color})
  })
  add('line',{x1:mid-180,x2:mid+180,y1:bottom,y2:bottom,stroke:gray})
  const tick = Math.min(span,1023)
  for (const v of (linear ? [-span,0,span] : [2**(-tick),1,2**tick])) {
    add('line',{x1:x(v),x2:x(v),y1:bottom,y2:bottom+6,stroke:gray})
    label(x(v),bottom+26,Number(v.toPrecision(4)).toString(),{'text-anchor':'middle',class:v>(linear ? 0 : 1)?'tick-right':'tick'})
  }
  label(24,bottom+59,`Excluded: ${top.excluded}    ·    Reference: ${linear ? 0 : 1}    ·    Intervals: 95% ${linear || top.method==='quasipoisson' ? 't' : 'Wald'}`,{fill:gray})
  return svg
}
