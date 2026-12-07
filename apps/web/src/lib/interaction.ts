namespace WUI {
    export interface SceneMarker { id:string; kind:'arrow'|'port'; position:WCode.Vec3; origin?:WCode.Vec3; label:string; title:string; disabled?:boolean; selected?:boolean }
    /** Projected controls share the scene camera and keep keyboard-accessible hit targets. */
    export class InteractionOverlay {
        element:HTMLDivElement;
        constructor(host:HTMLElement, public activate:(id:string)=>void) {
            this.element=document.createElement('div'); this.element.className='scene-interaction-overlay'; host.appendChild(this.element);
        }
        draw(markers:SceneMarker[], project:(p:WCode.Vec3)=>[number,number,number], width:number, height:number):void {
            this.element.replaceChildren(); this.element.hidden=!markers.length;
            const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'); svg.setAttribute('viewBox',`0 0 ${width} ${height}`); svg.classList.add('scene-placement-lines'); this.element.appendChild(svg);
            for(const m of markers) {
                const screen=project(m.position); let x=screen[0],y=screen[1];
                if(!Number.isFinite(x)||!Number.isFinite(y))continue;
                if(m.origin){
                    const from=project(m.origin),dx=x-from[0],dy=y-from[1],length=Math.hypot(dx,dy);
                    if(length>0.1&&length<48){x=from[0]+dx*48/length;y=from[1]+dy*48/length}
                    x=Math.max(30,Math.min(width-30,x));y=Math.max(24,Math.min(height-24,y));
                    const line=document.createElementNS(svg.namespaceURI,'line');for(const [k,v] of Object.entries({x1:from[0],y1:from[1],x2:x,y2:y}))line.setAttribute(k,String(v));
                    line.setAttribute('class',m.disabled?'is-blocked':'');svg.appendChild(line);
                    const len=Math.hypot(x-from[0],y-from[1]);
                    if(len>24){const ux=(x-from[0])/len,uy=(y-from[1])/len,tx=x-ux*20,ty=y-uy*20;
                        const tip=document.createElementNS(svg.namespaceURI,'polygon');
                        tip.setAttribute('points',`${tx},${ty} ${tx-ux*10-uy*5},${ty-uy*10+ux*5} ${tx-ux*10+uy*5},${ty-uy*10-ux*5}`);
                        tip.setAttribute('fill',m.disabled?'#aeb9b7':'#459a8d');svg.appendChild(tip);
                    }
                }
                const button=document.createElement('button');button.type='button';button.className='scene-marker scene-marker-'+m.kind+(m.selected?' selected':'');
                button.textContent=m.label;button.title=m.title;button.disabled=Boolean(m.disabled);button.style.left=x+'px';button.style.top=y+'px';
                button.dataset.markerId=m.id;button.setAttribute('aria-label',m.title);button.setAttribute('aria-pressed',String(Boolean(m.selected)));
                button.addEventListener('click',event=>{event.stopPropagation();this.activate(m.id)});this.element.appendChild(button);
            }
        }
        dispose():void{this.element.remove()}
    }
}
