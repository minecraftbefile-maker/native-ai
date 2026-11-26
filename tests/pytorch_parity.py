import sys, math, time, os
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(20261125)
D=int(os.getenv("NATIVEAI_PARITY_WIDTH", "32")); H=int(os.getenv("NATIVEAI_PARITY_HEADS", "4")); L=int(os.getenv("NATIVEAI_PARITY_LAYERS", "1")); CTX=int(os.getenv("NATIVEAI_PARITY_CONTEXT", "32")); FFW=4*D
LR=float(os.getenv("NATIVEAI_PARITY_LR", "0.0003")); WD=0.01; CLIP=float(os.getenv("NATIVEAI_PARITY_CLIP", "1.0")); ACCUM=int(os.getenv("NATIVEAI_PARITY_ACCUM", "4")); EPOCHS=int(os.getenv("NATIVEAI_PARITY_EPOCHS", "10"))
class RMSNorm(nn.Module):
    def __init__(self,d):
        super().__init__(); self.weight=nn.Parameter(torch.ones(d)); self.eps=1e-5
    def forward(self,x):
        return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+self.eps)*self.weight
class Block(nn.Module):
    def __init__(self):
        super().__init__(); self.n1=RMSNorm(D); self.q=nn.Parameter(torch.empty(D,D)); self.k=nn.Parameter(torch.empty(D,D)); self.v=nn.Parameter(torch.empty(D,D)); self.o=nn.Parameter(torch.empty(D,D)); self.n2=RMSNorm(D); self.gate=nn.Parameter(torch.empty(D,FFW)); self.up=nn.Parameter(torch.empty(D,FFW)); self.down=nn.Parameter(torch.empty(FFW,D))
    def forward(self,x):
        T=x.shape[1]; z=self.n1(x); q=z@self.q; k=z@self.k; v=z@self.v
        q=q.view(1,T,H,D//H).transpose(1,2); k=k.view(1,T,H,D//H).transpose(1,2); v=v.view(1,T,H,D//H).transpose(1,2)
        a=(q@k.transpose(-2,-1))/math.sqrt(D//H); mask=torch.triu(torch.ones(T,T,dtype=torch.bool),diagonal=1); a=a.masked_fill(mask,-torch.inf); a=torch.softmax(a,dim=-1); a=(a@v).transpose(1,2).contiguous().view(1,T,D)
        r=x+a@self.o; z=self.n2(r); y=(F.silu(z@self.gate)*(z@self.up))@self.down
        return r+y
class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.emb=nn.Parameter(torch.empty(256,D)); self.pos=nn.Parameter(torch.empty(CTX,D)); self.blocks=nn.ModuleList([Block() for _ in range(L)]); self.norm=RMSNorm(D); self.head=nn.Parameter(torch.empty(D,256)); self.init_weights()
    def init_weights(self):
        with torch.no_grad():
            self.emb.normal_(0,.02); self.pos.normal_(0,.01); self.head.normal_(0,1/math.sqrt(D))
            for b in self.blocks:
                for p in [b.q,b.k,b.v,b.o,b.gate,b.up]: p.normal_(0,1/math.sqrt(D))
                b.down.normal_(0,1/math.sqrt(FFW))
    def forward(self,ids):
        T=ids.shape[1]; x=self.emb[ids]+self.pos[:T].unsqueeze(0)
        for b in self.blocks:x=b(x)
        return self.norm(x)@self.head
class Factored:
    def __init__(self,p): self.p=p; self.shape=(p.shape[0], p.numel()//p.shape[0]); self.row=torch.zeros(self.shape[0]); self.col=torch.zeros(self.shape[1])
    def update(self,grad,scale):
        beta=.999; eps=1e-30
        g=(grad*scale).reshape(self.shape)
        row=g.square().mean(dim=1); col=g.square().mean(dim=0)
        self.row.mul_(beta).add_(row,alpha=1-beta); self.col.mul_(beta).add_(col,alpha=1-beta)
        mean=self.row.mean().clamp_min(eps); variance=(self.row[:,None]*self.col[None,:])/mean
        u=(g/torch.sqrt(variance+1e-8)).clamp(-1,1)
        with torch.no_grad(): self.p.add_((u+self.p.reshape(self.shape)*WD).reshape_as(self.p),alpha=-LR)
class Opt:
    def __init__(self,model): self.params=list(model.parameters()); self.states={p:Factored(p) for p in self.params}
    def step(self,n):
        norm2=sum(float((p.grad.double()**2).sum()) for p in self.params if p.grad is not None)
        divisor=float(max(1,n)); scale=1.0/divisor
        if CLIP>0 and norm2*scale*scale>CLIP*CLIP: scale=CLIP*divisor/math.sqrt(norm2)
        for p in self.params:
            self.states[p].update(p.grad,scale)
            p.grad=None

def load_native_checkpoint(model, filename):
    import struct
    raw=Path(filename).read_bytes(); off=8
    if raw[:8] == b"NAIGPT20":
        legacy=True; dims=struct.unpack_from("<6I",raw,off); off+=24; count=struct.unpack_from("<I",raw,off)[0]; off+=4
    elif raw[:8] == b"NAIGPT25":
        legacy=False; header=struct.unpack_from("<8I",raw,off); dims=header[:6]; count=header[6]; quant_bits=header[7]; off+=32
    else: raise AssertionError(f"unsupported checkpoint magic: {raw[:8]!r}")
    layers,width,heads,context,ffw,vocab=dims
    assert (layers,width,heads,context,ffw,vocab)==(L,D,H,CTX,FFW,256), dims
    if not legacy:
        assert quant_bits==0, "PyTorch parity fixture expects FP32 weights"
    tensors=[]
    for _ in range(count):
        if legacy:
            r,c,n=struct.unpack_from("<QQQ",raw,off); off+=24
        else:
            r,c,bits,qbytes,scales=struct.unpack_from("<QQQQQ",raw,off); off+=40
            assert bits==0 and qbytes==0 and scales==0
            n=r*c
        vals=torch.frombuffer(bytearray(raw[off:off+n*4]),dtype=torch.float32).clone().reshape(r,c); off+=n*4
        tensors.append(vals)
    assert off==len(raw), (off,len(raw))
    expected=[model.emb.data,model.pos.data,model.norm.weight.data,model.head.data]
    for b in model.blocks:
        expected += [b.n1.weight.data,b.q.data,b.k.data,b.v.data,b.o.data,b.n2.weight.data,b.gate.data,b.up.data,b.down.data]
    assert len(tensors)==len(expected)==count
    with torch.no_grad():
        for src,dst in zip(tensors,expected):
            assert src.shape==dst.reshape(src.shape).shape
            dst.copy_(src.reshape_as(dst))

def windows(data):
    out=[]; buf=[]
    for b in data:
        buf.append(b)
        if len(buf)==CTX+1:
            out.append(torch.tensor(buf,dtype=torch.long)); buf=[buf[-1]]
    if len(buf)>1:out.append(torch.tensor(buf,dtype=torch.long))
    return out

def eval_loss(m,ws):
    total=0.; n=0
    with torch.no_grad():
        for w in ws:
            x=w[:-1][None,:]; y=w[1:][None,:]; logits=m(x)
            total+=float(F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),reduction='sum')); n+=len(y.reshape(-1))
    return total/n

path=Path(sys.argv[1]); data=path.read_bytes(); ws=windows(data); m=Model(); load_native_checkpoint(m,sys.argv[2]); opt=Opt(m)
initial=eval_loss(m,ws); t0=time.perf_counter(); tokens=0; steps=0; accum=0; accum_tokens=0; step_loss=0.; loss_tokens=0
for ep in range(EPOCHS):
    for w in ws:
        x=w[:-1][None,:]; y=w[1:][None,:]; logits=m(x); n=len(y.reshape(-1)); loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1),reduction='sum'); loss.backward()
        step_loss+=float(loss.detach()); loss_tokens+=n; tokens+=n; accum+=1; accum_tokens+=n
        if accum>=ACCUM: opt.step(accum_tokens); steps+=1; accum=0; accum_tokens=0
    if accum: opt.step(accum_tokens); steps+=1; accum=0; accum_tokens=0
final=eval_loss(m,ws); elapsed=time.perf_counter()-t0
print(f'PyTorch {torch.__version__} CPU reference | initial_loss={initial:.8f} | final_loss={final:.8f} | mean_training_loss={step_loss/loss_tokens:.8f} | epochs={EPOCHS} | tokens={tokens} | optimizer_steps={steps} | seconds={elapsed:.6f} | tokens_per_second={tokens/elapsed:.2f}')
