"""Portable, read-only viewer of a G1 grid and an optional route in map metres."""
from __future__ import annotations

import base64
import json
from pathlib import Path
from string import Template

import cv2
import numpy as np

COLORS = ["#e2e8ee", "#ffffff", "#283949", "#ed603c"]


def grid_png(state: np.ndarray) -> str:
    """PNG rows run down from the top of the map. The source grid starts at the bottom."""
    bgr = np.array([list(bytes.fromhex(c[1:]))[::-1] for c in COLORS], np.uint8)
    _, png = cv2.imencode(".png", bgr[state[::-1]])
    return base64.b64encode(png).decode("ascii")


def write_view(path: str | Path, state: np.ndarray, origin: np.ndarray, cell: float, points=None) -> Path:
    """Embed the snapshot and route, with no network, robot or planner connection."""
    state = np.asarray(state, dtype=np.uint8)
    height, width = state.shape
    if not state.size:
        raise ValueError("The saved map has no grid cells to display")

    # A PNG starts at the top. Its pixel edges, not centres, correspond to the grid origin.
    x, y, w, h = cv2.boundingRect(state)
    route, length, ends = [], "未规划", ""
    if points is not None:
        xy = np.asarray(points, float)
        uv = (xy - origin) / cell
        uv[:, 1] = height - uv[:, 1]
        route = uv.round(5).tolist()
        length = f"{np.linalg.norm(np.diff(xy, axis=0), axis=1).sum():.2f} m"
        ends = "".join(f"<p><b>{label}</b> {a:.3f}, {b:.3f}</p>"
                       for label, (a, b) in zip(("A 起点", "B 终点"), xy[[0, -1]]))

    data = dict(origin=list(map(float, origin)), cell=float(cell), route=route,
                bounds=[x, height - y - h, w, h] if w else [0, 0, width, height])
    legend = "".join(f'<span><i style="background:{c}"></i>{s}</span>'
                     for c, s in zip(COLORS, ("未知", "可通行", "障碍", "落差")))
    html = _HTML.substitute(data=json.dumps(data, separators=(",", ":")), length=length, ends=ends, legend=legend,
                            png=grid_png(state), resolution=f"{cell:g}")
    path = Path(path)
    path.write_text(html, encoding="utf-8")
    return path


_HTML = Template("""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>G1 · 离线雷达地图</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f8fb;color:#192e44;font:15px/1.55 system-ui,sans-serif}
main{max-width:1300px;margin:auto;padding:0 3% 24px}header,footer,nav,.row{display:flex;align-items:center;gap:10px}
header{padding:20px 0;justify-content:space-between}h1{font-size:21px;margin:0}strong{font-size:13px;color:#085446;background:#cef3e5;border-radius:6px;padding:6px 11px}
article{display:grid;grid-template-columns:minmax(0,1fr) 315px;background:white;border:1px solid #d4dce6;border-radius:15px;overflow:hidden}
section{position:relative;min-height:clamp(470px,73vh,820px);background:#e2e8ee}
canvas{position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:crosshair}
nav{position:absolute;right:12px;top:12px;gap:4px}
button,textarea{color:inherit;background:white;font:inherit;border:1px solid #c9d4df;border-radius:8px;min-height:39px;padding:0 12px}
button{cursor:pointer;font-weight:600}button:enabled:hover{background:#eaf2ff}button:disabled{opacity:.45;cursor:default}
aside{padding:24px}h2{font-size:16px;margin:0}output{display:block;font-size:28px;font-weight:700;color:#1654ce;margin:8px 0}
p{margin:8px 0;color:#4d6278;font-variant-numeric:tabular-nums}b{color:#1654ce;margin-right:6px}
hr{margin:22px 0;border:0;border-top:1px solid #dfe6ed}small,footer{font-size:13px;color:#536679}
textarea{width:100%;resize:none;font:13px/1.5 ui-monospace,monospace;padding:7px;background:#f7f9fc;margin:6px 0 8px}
#copy{background:#1654ce;color:white;border-color:#1654ce}#hint{color:#63389d;font-weight:600}
footer{flex-wrap:wrap;padding-top:14px;gap:8px 18px}i{display:inline-block;width:13px;height:13px;border:1px solid #0002;border-radius:3px;margin-right:6px;vertical-align:-2px}
footer span:last-child{margin-left:auto}
@media(max-width:760px){article{display:block}section{height:53svh;min-height:300px}aside{padding:16px}header{padding:12px 0}h1{font-size:18px}
output{font-size:22px;margin:0}p{margin:5px 0}hr{margin:14px 0}footer span:last-child{margin-left:0}}
</style>
<main>
<header><h1>G1 · 雷达地图</h1><strong>离线只读 · 未连接机器人</strong></header>
<article>
<section><canvas aria-label="地图，蓝色为已计算路线，紫色为新选坐标"></canvas>
<nav><button id="out" aria-label="缩小">−</button><button id="plus" aria-label="放大">＋</button><button id="fit">全图</button></nav></section>
<aside>
<h2>已计算路线</h2><output>$length</output>$ends
<small>坐标单位为米。X 向右，Y 向上。</small>
<hr>
<h2>选取新坐标</h2>
<p>在白色区域依次点选起点和终点。拖动平移，滚轮或按钮缩放。</p>
<p id="hint" role="status">请选起点</p>
<textarea id="args" readonly rows="2" aria-label="重新规划参数" placeholder="选好两点后生成参数"></textarea>
<div class="row"><button id="copy" disabled>复制参数</button><button id="clear">清除选点</button></div>
<p><small>紫色选点仅供终端重新规划。页面不会更改原路线或发送指令。</small></p>
</aside>
</article>
<footer>$legend<span>分辨率 $resolution m / 格</span></footer>
</main>
<img hidden id="map" alt="" src="data:image/png;base64,$png">
<script>
const data=$data;
const get=id=>document.getElementById(id), map=get("map"), canvas=document.querySelector("canvas"), ctx=canvas.getContext("2d");
const args=get("args"), hint=get("hint"), copy=get("copy"), raw=document.createElement("canvas").getContext("2d");
let scale,ox,oy,drag,picks=[];
const screen=([u,v])=>[ox+u*scale,oy+v*scale];
function marker(p,label,color){
  const [x,y]=screen(p);
  ctx.beginPath();ctx.arc(x,y,13,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
  ctx.lineWidth=2;ctx.strokeStyle="white";ctx.stroke();ctx.fillStyle="white";
  ctx.font="bold 14px system-ui";ctx.textAlign="center";ctx.fillText(label,x,y+5);
}
function draw(){
  const w=canvas.clientWidth,h=canvas.clientHeight;
  ctx.clearRect(0,0,w,h);ctx.imageSmoothingEnabled=false;
  ctx.drawImage(map,ox,oy,map.naturalWidth*scale,map.naturalHeight*scale);
  const route=data.route,blue="#1654ce";
  if(route.length){
    ctx.beginPath();ctx.lineJoin="round";
    for(const p of route)ctx.lineTo(...screen(p));
    ctx.strokeStyle="white";ctx.lineWidth=6;ctx.stroke();ctx.strokeStyle=blue;ctx.lineWidth=3;ctx.stroke();
    marker(route[0],"A",blue);marker(route.at(-1),"B",blue);
  }
  picks.forEach((p,i)=>marker(p,String(i+1),"#713abd"));
  const max=90*data.cell/scale,unit=10**Math.floor(Math.log10(max));
  const metres=[5,2,1].find(n=>n*unit<=max)*unit,bar=metres*scale/data.cell;
  ctx.fillStyle="#ffffffeb";ctx.fillRect(12,h-48,bar+24,36);
  ctx.fillStyle="#192e44";ctx.font="bold 12px system-ui";ctx.fillText(Number(metres.toPrecision(2))+" m",24+bar/2,h-30);
  ctx.fillRect(24,h-23,bar,2);ctx.fillRect(24,h-27,2,6);ctx.fillRect(22+bar,h-27,2,6);
}
function fit(){
  const [x,y,w,h]=data.bounds,W=canvas.clientWidth,H=canvas.clientHeight,d=devicePixelRatio;
  canvas.width=W*d;canvas.height=H*d;ctx.setTransform(d,0,0,d,0,0);
  scale=Math.min((W-58)/w,(H-100)/h);ox=(W-w*scale)/2-x*scale;oy=(H-h*scale)/2-y*scale;draw();
}
function zoom(f,x=canvas.clientWidth/2,y=canvas.clientHeight/2){
  ox=x+(ox-x)*f;oy=y+(oy-y)*f;scale*=f;draw();
}
get("fit").onclick=fit;get("plus").onclick=()=>zoom(1.5);get("out").onclick=()=>zoom(1/1.5);
canvas.onwheel=e=>{e.preventDefault();zoom(e.deltaY>0?0.8:1.25,e.offsetX,e.offsetY)};
function select(next){
  picks=next;copy.disabled=picks.length<2;copy.textContent="复制参数";
  hint.textContent=["请选起点","已选起点，请选终点","已选两点，可复制参数"][picks.length];
  args.value=picks.map(([u,v],i)=>{
    const x=data.origin[0]+u*data.cell,y=data.origin[1]+(map.naturalHeight-v)*data.cell;
    return (i?"--goal ":"--start ")+x.toFixed(3)+" "+y.toFixed(3);
  }).join(" ");
  draw();
}
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.offsetX,e.offsetY,ox,oy]};
canvas.onpointermove=e=>{
  if(!drag)return;
  const dx=e.offsetX-drag[0],dy=e.offsetY-drag[1];
  if(Math.hypot(dx,dy)>4)drag.moved=true;
  if(drag.moved){ox=drag[2]+dx;oy=drag[3]+dy;draw()}
};
canvas.onpointercancel=()=>drag=null;
canvas.onpointerup=e=>{
  const moved=drag?.moved;drag=null;if(moved)return;
  const u=Math.floor((e.offsetX-ox)/scale),v=Math.floor((e.offsetY-oy)/scale);
  if(raw.getImageData(u,v,1,1).data[0]!==255){hint.textContent="请选择白色可通行区域";return}
  select([...(picks.length===2?[]:picks),[u+.5,v+.5]]);
};
get("clear").onclick=()=>select([]);
args.onclick=()=>args.select();
copy.onclick=async()=>{
  try{await navigator.clipboard.writeText(args.value);copy.textContent="已复制"}
  catch{args.select();hint.textContent="请手动复制已选中的参数"}
};
map.decode().then(()=>{
  raw.canvas.width=map.naturalWidth;raw.canvas.height=map.naturalHeight;raw.drawImage(map,0,0);
  new ResizeObserver(fit).observe(canvas);
});
</script></html>
""")
