import { useState } from 'react'
import { Download, Expand, Layers2 } from 'lucide-react'
import { imageSrc } from '../../services/api'
import { ImageLightbox, type LightboxItem } from './ImageLightbox'
import { SplitCompareView } from './SplitCompareView'
export interface ImagePanelItem { title: string; base64: string; meta?: string; downloadName?: string }
export interface ImageComparisonPair { id:string;label:string;left:ImagePanelItem;right:ImagePanelItem }
export function ImageCard({ item, loading, comparePairs = [], defaultPair }: { item: ImagePanelItem; loading?: boolean; comparePairs?: ImageComparisonPair[]; defaultPair?: string }) {
  const [lightbox, setLightbox] = useState<LightboxItem | null>(null)
  const [compareOpen,setCompareOpen]=useState(false);const [pairId,setPairId]=useState(defaultPair??comparePairs[0]?.id??'')
  const src = imageSrc(item.base64)
  const pair=comparePairs.find(p=>p.id===pairId)??comparePairs[0]
  const download = () => { const a = document.createElement('a'); a.href = src; a.download = item.downloadName ?? `${item.title.toLowerCase().replace(/[^a-z0-9]+/g, '_')}.png`; a.click() }
  return <><article className="image-card"><div className="image-card-head"><div><h3>{item.title}</h3>{item.meta && <span>{item.meta}</span>}</div><div className="image-tools">{comparePairs.length>0&&<button className={`icon-button ${compareOpen?'selected':''}`} title="Compare overlay" aria-label="Toggle compare overlay" onClick={()=>setCompareOpen(!compareOpen)}><Layers2 size={15}/></button>}<button className="icon-button" onClick={download} aria-label={`Download ${item.title} PNG`} title="Download PNG"><Download size={15}/></button><button className="icon-button" onClick={() => setLightbox({ src, title: item.title })} aria-label={`Inspect ${item.title}`} title="Inspect image"><Expand size={15}/></button></div></div>{compareOpen&&pair?<div className="image-frame image-comparator-frame"><div className="compare-pair-picker">{comparePairs.map(p=><button key={p.id} className={pair.id===p.id?'selected':''} onClick={()=>setPairId(p.id)}>{p.label}</button>)}</div><SplitCompareView left={imageSrc(pair.left.base64)} right={imageSrc(pair.right.base64)} leftLabel={pair.left.title} rightLabel={pair.right.title}/>{loading&&<span className="image-loading"><i className="spinner"/> Updating</span>}</div>:<button className="image-frame image-frame-button" aria-label={`Open ${item.title} in image inspector`} onClick={() => setLightbox({ src, title: item.title })}><img src={src} alt={item.title}/>{loading && <span className="image-loading"><i className="spinner"/> Updating</span>}</button>}</article>{lightbox && <ImageLightbox item={lightbox} onClose={() => setLightbox(null)}/>}</>
}
export function Base64ImageCard({ title, base64, subtitle, onInspect }: { title: string; base64: string; subtitle?: string; onInspect?: (item: LightboxItem) => void }) {
  const src = imageSrc(base64)
  return <div className="mini-image"><div className="mini-image-head"><b>{title}</b>{subtitle && <span className="mono">{subtitle}</span>}</div><button className="mini-image-frame" onClick={() => onInspect?.({ src, title })} aria-label={`Inspect ${title}`}><img src={src} alt={title}/></button></div>
}
