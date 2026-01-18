import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def unmerge(tokens, sources):
    """
    Restores sequence length using the source matrix.
    tokens:  [B, K, D]
    sources: [B, K, N_out]
    Returns: [B, N_out, D]
    """
    # Z_unmerged = S^T * Z_merged
    return torch.matmul(sources.transpose(1, 2), tokens)

def bipartite_soft_matching_and_merge(
    x,        # [B, L, D]
    sizes,    # [B, L]
    sources,  # [B, L, N_origin]
    num_merges
):
    """
    Performs bipartite matching and merges 'num_merges' tokens.
    Adapted for both Local (windowed) and Global merging.
    """
    B, L, D = x.shape
    _, _, N_origin = sources.shape
    
    if num_merges <= 0 or L <= 1:
        return x, sizes, sources

    # 1. Partition into A (even) and B (odd)
    # Ensure even split (handle odd L by ignoring last token for matching)
    protected = 1 if L % 2 != 0 else 0
    L_group = L - protected
    
    a_idx = torch.arange(0, L_group, 2, device=x.device)
    b_idx = torch.arange(1, L_group, 2, device=x.device)
    
    # 2. Compute Similarity (using x as proxy for Keys for efficiency)
    a_feat = x[:, a_idx, :] # [B, L/2, D]
    b_feat = x[:, b_idx, :] # [B, L/2, D]
    
    a_norm = F.normalize(a_feat, dim=-1)
    b_norm = F.normalize(b_feat, dim=-1)
    
    # Cosine similarity [B, L/2, L/2]
    sim = a_norm @ b_norm.transpose(-2, -1)
    
    # 3. Find best matches for A
    best_sim, best_b_idx = sim.max(dim=-1) # [B, L/2]
    
    # 4. Select top-r edges to merge
    safe_merges = min(num_merges, L_group // 2)
    _, a_topk_local_idx = best_sim.topk(safe_merges, dim=-1)
    
    # Map back to global indices
    a_merge_idx = a_idx[a_topk_local_idx]         # [B, r]
    b_target_local = best_b_idx.gather(1, a_topk_local_idx)
    b_merge_idx = b_idx[b_target_local]           # [B, r]
    
    # 5. Merge Step (Weighted Average)
    # Gather A and B data
    feat_A = x.gather(1, a_merge_idx.unsqueeze(-1).expand(-1, -1, D))
    size_A = sizes.gather(1, a_merge_idx)
    src_A  = sources.gather(1, a_merge_idx.unsqueeze(-1).expand(-1, -1, N_origin))
    
    feat_B = x.gather(1, b_merge_idx.unsqueeze(-1).expand(-1, -1, D))
    size_B = sizes.gather(1, b_merge_idx)
    src_B  = sources.gather(1, b_merge_idx.unsqueeze(-1).expand(-1, -1, N_origin))
    
    new_size = size_A + size_B
    # Proportional attention weighting
    new_feat = (feat_A * size_A.unsqueeze(-1) + feat_B * size_B.unsqueeze(-1)) / new_size.unsqueeze(-1)
    # Additive sources
    new_src = src_A + src_B
    
    # 6. Update and Compact
    # Create mask of kept tokens (Everything except the A's that were merged)
    keep_mask = torch.ones(B, L, dtype=torch.bool, device=x.device)
    keep_mask.scatter_(1, a_merge_idx, False)
    
    # Update B locations with new values (temporarily before masking)
    x_out = x.clone()
    x_out.scatter_(1, b_merge_idx.unsqueeze(-1).expand(-1, -1, D), new_feat)
    
    s_out = sizes.clone()
    s_out.scatter_(1, b_merge_idx, new_size)
    
    src_out = sources.clone()
    src_out.scatter_(1, b_merge_idx.unsqueeze(-1).expand(-1, -1, N_origin), new_src)
    
    # Apply mask to remove merged 'A' tokens
    flat_mask = keep_mask.view(-1)
    x_final = x_out.view(B*L, D)[flat_mask].view(B, -1, D)
    sizes_final = s_out.view(B*L)[flat_mask].view(B, -1)
    sources_final = src_out.view(B*L, N_origin)[flat_mask].view(B, -1, N_origin)
    
    return x_final, sizes_final, sources_final


class NucleotideEmbedding(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        # {'A': 0, 'C': 1, 'G': 2, 'T': 3, '[MASK]': 4}
        self.emb = nn.Embedding(5, d_model)

    def forward(self, x_ids):
        return self.emb(x_ids)


class LocalWindowSelfAttention(nn.Module):
    """Local window self-attention for O(N*W) complexity."""
    def __init__(self, d_model: int, window_size: int, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, D]
        returns: [B, N, D]
        """
        B, N, D = x.shape
        W = self.window_size
        H = self.num_heads

        # Pad N to multiple of W
        pad = (W - (N % W)) % W
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        Np = x.shape[1]
        num_windows = Np // W

        # Reshape into windows: [B, num_windows, W, D]
        xw = x.view(B, num_windows, W, D)

        # QKV projection and split into heads
        qkv = self.qkv(xw)  # [B, num_windows, W, 3D]
        qkv = qkv.view(B, num_windows, W, 3, H, self.head_dim)
        qkv = qkv.permute(3, 0, 1, 4, 2, 5)  # [3, B, num_windows, H, W, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)

        out = attn @ v  # [B, num_windows, H, W, head_dim]
        out = out.permute(0, 1, 3, 2, 4).reshape(B, num_windows, W, D)
        out = self.proj(out)

        # Flatten windows back
        out = out.reshape(B, Np, D)

        # Remove padding
        if pad:
            out = out[:, :N, :]
        return out


class FullSelfAttention(nn.Module):
    """Full self-attention for global context modeling."""
    def __init__(self, d_model: int, num_heads: int = 8):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, D]
        returns: [B, N, D]
        """
        B, N, D = x.shape
        H = self.num_heads

        # QKV projection
        qkv = self.qkv(x).view(B, N, 3, H, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, H, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = attn.softmax(dim=-1)

        out = attn @ v  # [B, H, N, head_dim]
        out = out.permute(0, 2, 1, 3).reshape(B, N, D)
        out = self.proj(out)
        return out


class TransformerBlock(nn.Module):
    """Pre-norm transformer block with configurable attention."""
    def __init__(self, d_model: int, attention: nn.Module, ffn_mult: int = 4):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = attention
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model),
            nn.GELU(),
            nn.Linear(ffn_mult * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class LocalEncoder(nn.Module):
    def __init__(self, d_model, num_layers, window_size, merges_per_window, num_heads=8):
        super().__init__()
        self.window_size = window_size
        self.merges_per_window = merges_per_window
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model,
                LocalWindowSelfAttention(d_model, window_size, num_heads)
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, sizes, sources):
        """
        x: [B, N, D]
        sources: [B, N, N] (Identity initially)
        Returns: [B, L, D], [B, L], [B, L, N]
        """
        B, N, D = x.shape
        _, _, N_origin = sources.shape
        W = self.window_size
        
        for layer in self.layers:
            # 1. Local Attention (Simulated via masking or windowing)
            # For brevity, using standard layer, in practice use windowed attn
            x = layer(x)
            
            # 2. Windowed Token Merging
            # Reshape into windows
            pad = (W - (x.shape[1] % W)) % W
            if pad > 0:
                x = F.pad(x, (0, 0, 0, pad))
                sizes = F.pad(sizes, (0, pad), value=1.0)
                sources = F.pad(sources, (0, 0, 0, pad), value=0.0)
            
            num_windows = x.shape[1] // W
            
            # Reshape to [B * num_windows, W, D] to reuse the generic merge function
            x_win = x.view(-1, W, D)
            sizes_win = sizes.view(-1, W)
            sources_win = sources.view(-1, W, N_origin)
            
            # Merge
            x_merged, s_merged, src_merged = bipartite_soft_matching_and_merge(
                x_win, sizes_win, sources_win, self.merges_per_window
            )
            
            # Flatten back
            x = x_merged.view(B, -1, D)
            sizes = s_merged.view(B, -1)
            sources = src_merged.view(B, -1, N_origin)
            
        return x, sizes, sources

class LatentEncoder(nn.Module):
    def __init__(self, d_model, num_layers, merges_per_layer, num_heads=8):
        super().__init__()
        self.merges_per_layer = merges_per_layer
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model,
                FullSelfAttention(d_model, num_heads)
            )
            for _ in range(num_layers)
        ])

    def forward(self, x, sizes, sources, disable_merging=False):
        """
        x: [B, L, D]
        sources: [B, L, L] (Identity tracking L->K)
        """
        for layer in self.layers:
            # 1. Global Attention
            x = layer(x)
            
            # 2. Global Token Merging (ToMe-style)
            if not disable_merging:
                x, sizes, sources = bipartite_soft_matching_and_merge(
                    x, sizes, sources, self.merges_per_layer
                )
        return x, sizes, sources

class LatentDecoder(nn.Module):
    def __init__(self, d_model, num_layers, num_heads=8):
        super().__init__()
        # Standard transformer blocks with full attention, no merging [20]
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model,
                FullSelfAttention(d_model, num_heads)
            )
            for _ in range(num_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class LocalDecoder(nn.Module):
    def __init__(self, d_model, num_layers, window_size=16, num_heads=8):
        super().__init__()
        self.window_size = window_size
        # Local decoder refines details with local attention
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model,
                LocalWindowSelfAttention(d_model, window_size, num_heads)
            )
            for _ in range(num_layers)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
    
    
class MergeDNA(nn.Module):
    def __init__(self, vocab_size=5, d_model=1024):
        super().__init__()
        self.d_model = d_model
        self.embedding = NucleotideEmbedding(d_model)
        
        window_size = 16
        self.local_encoder = LocalEncoder(d_model, num_layers=4, window_size=window_size, merges_per_window=8)
        self.latent_encoder = LatentEncoder(d_model, num_layers=20, merges_per_layer=14)
        self.latent_decoder = LatentDecoder(d_model, num_layers=4)
        self.local_decoder = LocalDecoder(d_model, num_layers=2, window_size=window_size)
        
        self.head = nn.Linear(d_model, 4) # Predict A,C,G,T

    def forward_local(self, x_ids):
        """Runs embedding and local encoder (N -> L)"""
        B, N = x_ids.shape
        x = self.embedding(x_ids)
        
        # Init S_local as Identity [B, N, N]
        s_local_init = torch.eye(N, device=x.device).unsqueeze(0).repeat(B, 1, 1)
        sizes_init = torch.ones(B, N, device=x.device)
        
        # Local Encode
        z_L, sizes_L, s_local = self.local_encoder(x, sizes_init, s_local_init)
        return z_L, sizes_L, s_local

    def forward_latent_and_decode(self, z_L, sizes_L, s_local, disable_merging=False):
        """
        Runs Latent Enc -> Unmerge -> Latent Dec -> Unmerge -> Local Dec
        L -> K -> L -> L -> N -> N
        """
        B, L, D = z_L.shape
        
        # Init S_latent as Identity [B, L, L] to track L->K merging
        s_latent_init = torch.eye(L, device=z_L.device).unsqueeze(0).repeat(B, 1, 1)
        
        # 1. Latent Encoder (L -> K)
        z_K, sizes_K, s_latent = self.latent_encoder(z_L, sizes_L, s_latent_init, disable_merging)
        
        # 2. Unmerge K -> L (Latent Decoding Prep)
        # Distribute K tokens back to L positions using s_latent
        z_L_rec_input = unmerge(z_K, s_latent)
        
        # 3. Latent Decoder (L -> L)
        z_L_hat = self.latent_decoder(z_L_rec_input)
        
        # 4. Unmerge L -> N (Local Decoding Prep)
        # Distribute L tokens back to N positions using s_local
        x_rec_input = unmerge(z_L_hat, s_local)
        
        # 5. Local Decoder (N -> N)
        x_hat = self.local_decoder(x_rec_input)
        
        # 6. Logits
        logits = self.head(x_hat)
        
        return logits, s_latent, z_K

    def forward(self, x_ids, disable_latent_merge=False):
        # 1. Local Pass
        z_L, sizes_L, s_local = self.forward_local(x_ids)
        
        # 2. Latent + Decode Pass
        logits, s_latent, z_K = self.forward_latent_and_decode(
            z_L, sizes_L, s_local, disable_latent_merge
        )
        
        return {
            "logits": logits,
            "z_L": z_L,
            "sizes_L": sizes_L,
            "s_local": s_local,
            "s_latent": s_latent
        }
        
        
        
        
class MergeDNALoss(nn.Module):
    def __init__(self, model: MergeDNA, lambda_latent=0.25):
        super().__init__()
        self.model = model
        self.lambda_latent = lambda_latent
        self.ce_loss = nn.CrossEntropyLoss()

    def sample_amtm_mask(self, s_latent, s_local, mask_ratio=0.15):
        """
        Generates masks for informative tokens (unmerged ones).
        Logic: P(mask) ~ 1 / group_size.
        """
        g = s_latent.sum(dim=-1, keepdim=True) # [B, K, 1]
        g = torch.clamp(g, min=1.0)
        
        # Weight w_i = 1 / g_i
        w = 1.0 / g
        # Compute unnormalized probabilities for L tokens
        p_L_unnorm = torch.matmul(s_latent.transpose(1, 2), w).squeeze(-1) # [B, L]
        
        # Normalize
        probs = p_L_unnorm / (p_L_unnorm.sum(dim=-1, keepdim=True) + 1e-6)
        
        # Sample L indices
        B, L = probs.shape
        num_mask = max(1, int(L * mask_ratio))
        mask_indices = torch.multinomial(probs, num_mask, replacement=False)
        
        # Create Boolean Mask [B, L]
        mask_L = torch.zeros(B, L, device=s_latent.device, dtype=torch.bool)
        mask_L.scatter_(1, mask_indices, True)
        
        # Project Mask L -> N using s_local [B, L, N]
        # If L is masked, all constituent N are masked.
        mask_N = torch.matmul(s_local.transpose(1, 2), mask_L.unsqueeze(-1).float()).squeeze(-1)
        
        return mask_N > 0.5 # [B, N]

    def forward(self, x_ids, targets):

        #  MTR Loss (Full Optimization)
        out_mtr = self.model(x_ids)
        loss_mtr = self.ce_loss(out_mtr["logits"].permute(0, 2, 1), targets)


        #  Latent MTR Loss (Fix Local Encoder)
        z_L_detached = out_mtr["z_L"].detach()
        sizes_L_detached = out_mtr["sizes_L"].detach()
        s_local_detached = out_mtr["s_local"].detach()
        
        # Run second stage only
        logits_latent, _, _ = self.model.forward_latent_and_decode(
            z_L_detached, sizes_L_detached, s_local_detached
        )
        loss_latent = self.ce_loss(logits_latent.permute(0, 2, 1), targets)
        

        # AMTM Loss
        with torch.no_grad():
            s_latent_guide = out_mtr["s_latent"]
            s_local_guide = out_mtr["s_local"]
            mask = self.sample_amtm_mask(s_latent_guide, s_local_guide)
            
        # Apply mask (index 4 is [MASK])
        x_masked = x_ids.clone()
        x_masked[mask] = 4

        # Forward with latent merging DISABLED
        out_amtm = self.model(x_masked, disable_latent_merge=True)
        logits_amtm = out_amtm["logits"]

        # Loss only on masked tokens
        logits_flat = logits_amtm.reshape(-1, 4)
        targets_flat = targets.reshape(-1)
        mask_flat = mask.reshape(-1)
        
        loss_amtm = F.cross_entropy(logits_flat[mask_flat], targets_flat[mask_flat])

        # Total Loss
        # L_total = L_MTR + lambda * L_Latent_MTR + L_AMTM
        total_loss = loss_mtr + (self.lambda_latent * loss_latent) + loss_amtm

        return total_loss, {
            "mtr": loss_mtr.item(),
            "latent": loss_latent.item(),
            "amtm": loss_amtm.item()
        }



# tests for step-by-step data flow
if __name__ == "__main__":
    torch.manual_seed(42)

    B, N, D = 2, 64, 128  # batch=2, sequence=64 nucleotides, dim=128
    W = 16                 # window size
    num_heads = 8

    emb = NucleotideEmbedding(d_model=D)
    x_ids = torch.randint(0, 4, (B, N))  # Random DNA: 0=A, 1=C, 2=G, 3=T
    x = emb(x_ids)

    local_attn = LocalWindowSelfAttention(d_model=D, window_size=W, num_heads=num_heads)
    x_attn = local_attn(x)

    # Initialize tracking tensors
    sizes = torch.ones(B, N)
    sources = torch.eye(N).unsqueeze(0).repeat(B, 1, 1)  # Identity matrix

    num_merges = 4
    x_merged, sizes_merged, sources_merged = bipartite_soft_matching_and_merge(
        x_attn, sizes, sources, num_merges
    )

    local_encoder = LocalEncoder(
        d_model=D, num_layers=2, window_size=W, merges_per_window=4
    )

    # Fresh start with original embeddings
    sizes_init = torch.ones(B, N)
    sources_init = torch.eye(N).unsqueeze(0).repeat(B, 1, 1)

    z_L, sizes_L, s_local = local_encoder(x, sizes_init, sources_init)  # in each window, 16 --> 12, 12*4=48, 3*16, 16 --> 12, 12*3=36

    L = z_L.shape[1]
    latent_encoder = LatentEncoder(
        d_model=D, num_layers=2, merges_per_layer=4
    )

    # Initialize latent source matrix (tracks L -> K merging)
    s_latent_init = torch.eye(L).unsqueeze(0).repeat(B, 1, 1)

    z_K, sizes_K, s_latent = latent_encoder(z_L, sizes_L, s_latent_init)  # 36 --> 32 --> 28

    z_L_rec = unmerge(z_K, s_latent)

    latent_decoder = LatentDecoder(d_model=D, num_layers=2)
    z_L_hat = latent_decoder(z_L_rec)

    x_rec = unmerge(z_L_hat, s_local)

    local_decoder = LocalDecoder(d_model=D, num_layers=2, window_size=W)
    x_hat = local_decoder(x_rec)
    
    head = nn.Linear(D, 4)
    logits = head(x_hat)

    targets = x_ids.clone()
    loss_fn = nn.CrossEntropyLoss()
    loss_mtr = loss_fn(logits.permute(0, 2, 1), targets)

    class TestMergeDNA(MergeDNA):
        def __init__(self):
            nn.Module.__init__(self)
            d_model = 128
            window_size = 16
            self.d_model = d_model
            self.embedding = NucleotideEmbedding(d_model)
            self.local_encoder = LocalEncoder(d_model, num_layers=2, window_size=window_size, merges_per_window=4)
            self.latent_encoder = LatentEncoder(d_model, num_layers=2, merges_per_layer=4)
            self.latent_decoder = LatentDecoder(d_model, num_layers=2)
            self.local_decoder = LocalDecoder(d_model, num_layers=2, window_size=window_size)
            self.head = nn.Linear(d_model, 4)

    model = TestMergeDNA()
    out = model(x_ids)

    loss_module = MergeDNALoss(model)
    total_loss, loss_dict = loss_module(x_ids, targets)