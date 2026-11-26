from pathlib import Path
import sys,os,json,time,traceback
R=Path(__file__).resolve().parents[2];W=R/'work/lane_geometry';O=R/'outputs/lane_geometry/klein_paired_training';O.mkdir(exist_ok=True)
ROOT=Path('/path/to/user-home/Documents/Codex/2026-11-04/files-mentioned-by-the-user-snow');sys.path.insert(0,str(ROOT/'work/klein_local_20/dependencies'));sys.path.append(str(ROOT/'work/editor_api/dependencies'))
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(W/'klein_training_dependencies'))
import torch
from diffusers import Flux2Transformer2DModel,Flux2KleinPipeline,BitsAndBytesConfig
from peft import LoraConfig,get_peft_model_state_dict,set_peft_model_state_dict

def status(**k):(O/'status.json').write_text(json.dumps(dict(updated_at=time.time(),**k),indent=2))
start=time.time();torch.set_num_threads(4);torch.manual_seed(20261121)
try:
 assert (W/'klein_base/download_verified.json').exists()
 status(phase='loading_nf4_base')
 model=Flux2Transformer2DModel.from_pretrained(W/'klein_base/transformer',local_files_only=True,torch_dtype=torch.float16,quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.float16),device_map={'':'cuda:0'})
 model.requires_grad_(False)
 for m in model.modules():
  if hasattr(m,'compute_dtype'):m.compute_dtype=torch.float16
 model.add_adapter(LoraConfig(r=4,lora_alpha=4,init_lora_weights='gaussian',target_modules=['to_q','to_k','to_v','to_out.0']))
 model.enable_gradient_checkpointing();model.train()
 params=[p for p in model.parameters() if p.requires_grad]
 for p in params:p.data=p.data.float()
 opt=torch.optim.AdamW(params,lr=1e-4);scaler=torch.amp.GradScaler('cuda')
 emb=torch.load(R/'outputs/lane_geometry/klein_comparator/prompt_embeds.pt',map_location='cuda',weights_only=True).half();txtids=Flux2KleinPipeline._prepare_text_ids(emb).cuda()

 import random
 manifest=json.loads((R/'work/road_restoration/manifest.json').read_text());train_ids=sorted(r['id'] for r in manifest if r['split']=='train');assert len(train_ids)==2261
 paths=[W/'klein_full_cache'/(sid+'_512.pt') for sid in train_ids];assert all(p.exists() for p in paths)
 checkpoint=O/'latest.pt';done=0;records=[];overflow_events=[];rng=random.Random(20261121)
 order=list(range(len(paths)));orders=[]
 for epoch in range(3):rng.shuffle(order);orders.extend(order.copy())
 if checkpoint.exists():
  ck=torch.load(checkpoint,map_location='cpu',weights_only=False);set_peft_model_state_dict(model,ck['adapter']);opt.load_state_dict(ck['optimizer']);scaler.load_state_dict(ck['scaler']);done=ck['step'];records=ck['records'];overflow_events=ck.get('overflow_events',[]);torch.set_rng_state(ck['rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
 def save(step):
  ck={'adapter':{k:v.detach().cpu() for k,v in get_peft_model_state_dict(model).items()},'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'step':step,'records':records,'overflow_events':overflow_events,'amp_recovery':'Bounded same-batch retries with scaler backoff; no successful update counted for skipped steps','rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'train_ids':train_ids,'base_revision':'a3b4f4849157f664bdbc776fd7453c2783562f4d','rank':4,'target_modules':['to_q','to_k','to_v','to_out.0']};tmp=O/'latest.tmp';torch.save(ck,tmp);tmp.replace(checkpoint)
 pilot_pending=done<200
 for i in range(done,len(orders)):
  deadline=json.loads((R/'outputs/lane_geometry/work_deadline.json').read_text())['deadline_utc']
  if time.time()>deadline-600:save(i);status(phase='deadline_checkpointed',step=i,total=len(orders));break
  d=torch.load(paths[orders[i]],map_location='cuda',weights_only=False);assert d['split']=='train';clean=d['clean'];source=Flux2KleinPipeline._pack_latents(d['snowy']).half();ids=torch.cat([d['target_ids'],d['source_ids']],dim=1)
  t0=time.time();opt.zero_grad(set_to_none=True);noise=torch.randn_like(clean);sigma=torch.rand(1,device='cuda').clamp(.001,.999);x=(1-sigma[:,None,None,None])*clean+sigma[:,None,None,None]*noise;x=Flux2KleinPipeline._pack_latents(x).half().requires_grad_(True);target=Flux2KleinPipeline._pack_latents(noise-clean)
  for attempt in range(6):
   opt.zero_grad(set_to_none=True);x.grad=None
   with torch.autocast('cuda',dtype=torch.float16):pred=model(hidden_states=torch.cat([x,source],dim=1),encoder_hidden_states=emb,timestep=sigma,img_ids=ids,txt_ids=txtids,guidance=None,return_dict=False)[0][:,:x.shape[1]];loss=(pred.float()-target.float()).square().mean()
   assert torch.isfinite(loss),'Nonfinite forward loss: stop rather than hide model failure'
   scaler.scale(loss).backward();scaler.unscale_(opt)
   if all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
    gn=torch.nn.utils.clip_grad_norm_(params,1.);scaler.step(opt);scaler.update();break
   old_scale=scaler.get_scale();before_bad=[p.detach().clone() for p in params]
   scaler.step(opt);scaler.update()  # GradScaler detects Inf, skips optimizer update, and backs off.
   assert all(torch.equal(a,p) for a,p in zip(before_bad,params)), 'Bad-gradient update changed parameters'
   del before_bad
   assert scaler.get_scale()<old_scale,'Expected scaler backoff after overflow'
   event={'data_position':i+1,'id':d['id'],'attempt':attempt+1,'finite_forward_loss':float(loss),'old_scale':old_scale,'new_scale':scaler.get_scale(),'parameters_unchanged_on_skip':True};overflow_events.append(event);print('AMP_OVERFLOW_RETRY',event,flush=True);status(phase='recovering_amp_overflow',step=i,total=len(orders),event=event)
  else:raise RuntimeError('Nonfinite gradients persisted after six bounded same-batch retries')
  if (i+1)%20==0:records.append(dict(step=i+1,loss=loss.item(),seconds=time.time()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30));print(records[-1],flush=True);status(phase='training',step=i+1,total=len(orders),records=records[-10:],amp_overflow_retries=len(overflow_events))
  if (i+1)%100==0 or i==0:save(i+1)
  if (pilot_pending and i+1==200) or (done<2261 and i+1==2261):
   save(i+1)
   model.eval()
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
    probe_inputs={'hidden_states':torch.cat([x.detach(),source],dim=1),'encoder_hidden_states':emb,'timestep':sigma,'img_ids':ids,'txt_ids':txtids}
    probe_prediction=model(**probe_inputs,guidance=None,return_dict=False)[0]
   torch.save({'inputs':{k:v.cpu() for k,v in probe_inputs.items()},'prediction':probe_prediction.cpu(),'target_tokens':x.shape[1],'step':i+1},O/'pilot_prediction_reference.pt')
   status(phase='pilot_complete' if i+1==200 else 'epoch_review',step=i+1,total=len(orders),warning='Paused at planned pilot boundary for output comparison before full continuation.');break
 else:
  save(len(orders));model.eval()
  with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
   probe_inputs={'hidden_states':torch.cat([x.detach(),source],dim=1),'encoder_hidden_states':emb,'timestep':sigma,'img_ids':ids,'txt_ids':txtids}
   probe_prediction=model(**probe_inputs,guidance=None,return_dict=False)[0]
  torch.save({'inputs':{k:v.cpu() for k,v in probe_inputs.items()},'prediction':probe_prediction.cpu(),'target_tokens':x.shape[1],'step':len(orders)},O/'pilot_prediction_reference.pt')
  status(phase='complete',step=len(orders),total=len(orders),records=records[-10:],amp_overflow_retries=len(overflow_events),warning='Flow loss is not lane accuracy. Requires held-out visual/geometry comparisons before promotion.')
except Exception as e:
 status(phase='failed',error=repr(e),traceback=traceback.format_exc(),seconds=time.time()-start);raise
