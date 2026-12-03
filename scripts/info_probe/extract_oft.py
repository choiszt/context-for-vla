#!/usr/bin/env python3
"""OpenVLA-OFT features for the information probes.

The features stored here are the action-head input of the model; the I_feat read-out (see probe.py) is computed on them.

GPU only. OFT runtime: a python environment with the transformers fork whose LlamaSdpaAttention is bidirectional, and
openvla-oft = upstream e4287e94 + the project's constants patch (OFT_REPO or --oft-repo points at that checkout). One
environment per process (oft_model.import_oft). LIBERO and RoboMME.

Model inputs = what the evaluation server feeds the model (scripts/oft/oft_policy.py OftAdapter._sample and
OftModel.predict):
  load     oft_policy.OftModel(step_dir, env, merge=True): base bf16 + LoRA merged (as both evaluations ran) + the L1
           head (loaded by OftModel, never called here), eval(); inference_mode, no autocast
  images   per camera, primary first: resize_with_pad 224 (PIL bilinear) -> OFT 90 %-area center crop ->
           PrismaticImageProcessor (DINOv2 + SigLIP normalisation, 6 channels per camera), concatenated. The bundle's
           frames are the release's: LIBERO corpus frames already rotated like the runner's (256 px, not flipped again);
           RoboMME release JPEGs (cv2 q95) already PIL-decoded = what the server's JPEG q95 round trip yields, so it is
           not repeated. --blank-images: every camera zeros before the resize (ip_common.Frames).
  prompt   oft_model.prompt_ids: BOS + "In: What action should the robot take to {text}?\\nOut:" + token 29871 (the
           U+2581 'empty' piece), text verbatim; refused (never truncated) above the checkpoint's max_prompt_tokens,
           as the server does
  forward  upstream predict_action up to the action head: A = H*D placeholder ids + </s> appended, fake labels mark the
           placeholders and their embeddings are zeroed (no action enters), [BOS | P patches | prompt | A slots | </s>],
           the fork's bidirectional Llama. The L1 action head is never run.
Positions (C cameras, P = 256 C patches, Lt = prompt tokens incl. BOS and 29871):
  0 BOS | 1 + 256 c .. 256 (c + 1) camera c | P+1 .. P+Lt-1 prompt (29871 at P+Lt-1) | P+Lt .. P+Lt+A-1 slots | </s>
The head reads hidden_states[-1] (after the final RMSNorm) at [P+Lt-1, P+Lt-1+A) -- the 29871 position and the
first A-1 slots -- and views it as (H, D*4096): head row t = window positions t*D .. t*D+D-1.

Features (ip_common.FeatureWriter, float16; layers = ip_common.select_layers(32, --layers) = hidden states after those
decoder layers, hidden_states[i + 1]; the last selected is hidden_states[-1], the head's input):
  h_img        F x L x C x 4096  mean over each camera's 256 patch positions
  h_txt        F x L x 4096      mean over the prompt tokens between BOS and 29871 (P+1 .. P+Lt-2)
  g_img        F x 4 x 4096      ip_common.grid_means of the primary camera's 16 x 16 patches, last layer
  head_act     F x H x 4096      head window reshaped (H, D, 4096), mean over D (row t = the head's row t)
  head_patches F x C x 4096      projector output (text-independent visual tokens), mean per camera
Checks (abort with a message): checkpoint structure for this env (oft_policy.checkpoint_problems); bidirectional
attention on the first frame (the BOS state must change when the images change, impossible under causal attention);
head-window parity with predict_action(action_head=None) at batch 1 on 2 frames (recorded; abort on misalignment).
Batch 1 (default) is the evaluation's exact computation; --batch > 1 only groups consecutive frames sharing one prompt
(equal lengths, all-ones mask, no padding), which can differ from batch 1 by bf16 rounding.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ip_common as ipc  # noqa: E402

FAMILY = 'openvla-oft'
ENVS = ('libero', 'robomme')
PATCH_SIDE = 16            # 224 px / 14 px patches per camera
ATTN_MARGIN = 10.0         # the image-induced BOS change must exceed 10 x the change between two identical passes
PARITY_REL_MAX = 1e-2      # head window vs predict_action at batch 1: expected 0, a shifted window gives ~1
DEFAULT_OFT_REPO = '/tmp/context-vla-oft-20261006/openvla-oft'


def prompt_runs(prompts, size, n):
    """(start, stop) over the first n frames: at most `size` consecutive frames sharing one prompt string, so a batch
    never needs padding (equal lengths, all-ones attention mask: the evaluation's unmasked SDPA path)."""
    s = 0
    while s < n:
        e = s + 1
        while e < n and e - s < size and prompts[e] == prompts[s]:
            e += 1
        yield s, e
        s = e


def model_images(sp, cd, raw):
    """oft_policy.OftAdapter.model_images for one frame (cameras primary first) minus the RoboMME JPEG round trip (the
    bundle's RoboMME frames already are its result): resize_with_pad 224, then OFT's 90 %-area center crop."""
    return [cd.center_crop(np.array(sp.resize_with_pad(np.asarray(x)), dtype=np.uint8, copy=True)) for x in raw]


class OftExtractor:
    def __init__(self, a, cameras):
        import torch
        import oft_policy as sp
        import oft_model as om
        import cvla_oft_data as cd
        self.torch, self.sp, self.om, self.cd = torch, sp, om, cd
        self.device, self.cameras = 'cuda', tuple(cameras)
        started = time.time()
        self.m = sp.OftModel(Path(a.checkpoint), a.env, device=self.device, merge=True)
        self.load_s = round(time.time() - started, 1)
        self.vla, self.U = self.m.vla, self.m.U
        vb = self.vla.vision_backbone
        self.C, self.per, self.P = len(self.cameras), int(vb.get_num_patches()), int(om.num_patches(self.vla))
        self.H, self.D = int(self.U.H), int(self.U.D)
        self.A = self.H * self.D
        self.n_layers = int(self.vla.language_model.config.num_hidden_layers)
        self.layers = ipc.select_layers(self.n_layers, a.layers)
        self.dtype = next(self.vla.parameters()).dtype
        if (vb.get_num_images_in_input() != self.C or self.per != PATCH_SIDE ** 2 or self.P != self.per * self.C
                or self.vla.training or self.m.head.training or self.dtype != torch.bfloat16 or not self.m.merged
                or self.layers[-1] != self.n_layers - 1):
            raise SystemExit('unexpected model state: images in input %d (bundle cameras %d), patches/camera %d, P %d, '
                             'training %s, dtype %s, merged %s, layers %s'
                             % (vb.get_num_images_in_input(), self.C, self.per, self.P, self.vla.training, self.dtype,
                                self.m.merged, self.layers))
        self._ids = {}

    def ids(self, text, b):
        """B x Lt prompt ids (oft_model.prompt_ids, the serving prefix), cached per text."""
        p = self._ids.get(text)
        if p is None:
            p = [int(x) for x in self.om.prompt_ids(self.U, self.m.tokenizer, text)]
            if len(p) > self.m.max_prompt_tokens:
                raise SystemExit('prompt has %d OpenVLA tokens > %d (the server refuses, never truncates): %r'
                                 % (len(p), self.m.max_prompt_tokens, text[:120]))
            if len(p) < 3 or p[-1] != self.om.EMPTY_TOKEN:
                raise SystemExit('prompt ids do not end in the 29871 token: %r' % p[-5:])
            self._ids[text] = p
        return self.torch.tensor([p] * b, dtype=self.torch.long, device=self.device)

    def pixels(self, raw_frames):
        """[[image per camera] per frame] -> B x 6C x 224 x 224 bf16, as OftModel.predict builds pixel_values."""
        pv = [self.cd.pixel_values(self.m.image_transform, model_images(self.sp, self.cd, raw)) for raw in raw_frames]
        return self.torch.stack(pv).to(self.device, self.torch.bfloat16)

    def forward(self, pv, ids0):
        """modeling_prismatic predict_action + _regression_or_discrete_prediction up to the head: hidden states
        (embeddings, then one per decoder layer; the last after the final RMSNorm) and the projector output."""
        torch, vla = self.torch, self.vla
        b, lt = ids0.shape
        ids, am = vla._prepare_input_for_action_prediction(ids0, torch.ones_like(ids0))
        labels = vla._prepare_labels_for_action_prediction(torch.full_like(ids0, self.U.IGNORE_INDEX), ids)
        slots = vla._process_action_masks(labels)
        if int(slots.sum()) != b * self.A or not bool(slots[:, lt:lt + self.A].all()):
            raise RuntimeError('action-slot mask is not exactly the %d placeholders after the prompt' % self.A)
        emb = vla.get_input_embeddings()(ids) * ~slots.unsqueeze(-1)
        patches = vla._process_vision_features(pv, None, False)
        x, xm = vla._build_multimodal_attention(emb, patches, am)
        out = vla.language_model.model(inputs_embeds=x, attention_mask=xm, use_cache=False, output_hidden_states=True,
                                       return_dict=True)
        hs = out.hidden_states
        if len(hs) != self.n_layers + 1 or hs[-1].shape[1] != self.P + lt + self.A + 1 or patches.shape[1] != self.P:
            raise RuntimeError('unexpected shapes: %d hidden states, sequence %d (expected %d), patches %s'
                               % (len(hs), hs[-1].shape[1], self.P + lt + self.A + 1, tuple(patches.shape)))
        return hs, patches

    def window(self, hs, lt):
        """The action head's input: hidden_states[-1][:, P+Lt-1 : P+Lt-1+A]."""
        s = self.P + lt - 1
        return hs[-1][:, s:s + self.A]

    def per_camera(self, tokens, offset):
        """B x T x H -> B x C x H float32: mean over each camera's 256 positions starting at offset."""
        return self.torch.stack([tokens[:, offset + c * self.per:offset + (c + 1) * self.per].float().mean(1)
                                 for c in range(self.C)], 1)

    def features(self, hs, patches, lt):
        torch, P = self.torch, self.P
        h_img = torch.stack([self.per_camera(hs[i + 1], 1) for i in self.layers], 1)
        h_txt = torch.stack([hs[i + 1][:, P + 1:P + lt - 1].float().mean(1) for i in self.layers], 1)
        win = self.window(hs, lt).float()
        head_act = win.reshape(win.shape[0], self.H, self.D, -1).mean(2)
        g_img = ipc.grid_means(hs[-1][:, 1:1 + self.per].float().cpu().numpy(), PATCH_SIDE)
        return {'h_img': h_img.cpu().numpy(), 'h_txt': h_txt.cpu().numpy(), 'g_img': g_img,
                'head_act': head_act.cpu().numpy(), 'head_patches': self.per_camera(patches, 0).cpu().numpy()}

    def attention_check(self, raw, text):
        """The fork's bidirectional attention, functionally: under causal attention position 0 (BOS) attends only to
        itself, so its last-layer state cannot depend on the images that follow it; under OFT's attention it must."""
        ids0 = self.ids(text, 1)

        def bos(images):
            hs, _ = self.forward(self.pixels([images]), ids0)
            return hs[-1][0, 0].float()

        same, again = bos(raw), bos(raw)
        other = bos([255 - np.asarray(x, np.uint8) for x in raw])
        change, repeat = float((other - same).abs().max()), float((again - same).abs().max())
        rec = {'ok': bool(change > 0 and change > ATTN_MARGIN * repeat), 'bos_max_abs_change': change,
               'bos_rel_change': float((other - same).norm() / same.norm().clamp_min(1e-12)),
               'bos_max_abs_repeat': repeat, 'altered_input': 'every camera image inverted (255 - x), same prompt',
               'rule': 'ok if change > 0 and change > %g x repeat' % ATTN_MARGIN}
        try:
            import inspect
            from transformers.models.llama import modeling_llama
            rec['sdpa_source_is_causal_false'] = 'is_causal=False' in inspect.getsource(
                modeling_llama.LlamaSdpaAttention.forward)
        except Exception as exc:  # informational only
            rec['sdpa_source_is_causal_false'] = repr(exc)[:160]
        return rec

    def parity(self, frames, indices):
        """forward()'s head window vs the action hidden states upstream predict_action returns for the same frame at
        batch 1 (action_head=None: its discrete branch; the L1 head is not run)."""
        torch, out = self.torch, []
        for f in indices:
            b = frames.batch(f, f + 1)
            pv = self.pixels([[b['images'][c][0] for c in self.cameras]])
            ids0 = self.ids(b['prompt'][0], 1)
            hs, _ = self.forward(pv, ids0)
            win = self.window(hs, ids0.shape[1]).float()
            _, ref = self.vla.predict_action(input_ids=ids0, attention_mask=torch.ones_like(ids0), pixel_values=pv,
                                             unnorm_key='cvla', proprio=None, proprio_projector=None, action_head=None,
                                             noisy_action_projector=None, use_film=False)
            ref = ref.float()
            if tuple(ref.shape) != tuple(win.shape):
                raise SystemExit('PARITY FAILED: predict_action window %s, ours %s'
                                 % (tuple(ref.shape), tuple(win.shape)))
            out.append({'frame': int(f), 'max_abs_diff': float((ref - win).abs().max()),
                        'rel_diff': float((ref - win).norm() / ref.norm().clamp_min(1e-12)),
                        'window_shape': list(ref.shape), 'prompt_tokens': int(ids0.shape[1])})
        return out


def runtime_versions(torch):
    out = {'python': platform.python_version(), 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
           'gpu': torch.cuda.get_device_name(0), 'numpy': np.__version__, 'oft_repo': os.environ.get('OFT_REPO')}
    for name in ('transformers', 'peft', 'timm', 'tokenizers'):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, '__version__', '?')
            if name == 'transformers':
                out['transformers_file'] = getattr(mod, '__file__', None)
        except ImportError:
            out[name] = None
    return out


def log(**kw):
    print(json.dumps(kw, default=str), flush=True)


def main():
    ap = ipc.common_args(__doc__)
    ap.add_argument('--oft-repo', default=os.environ.get('OFT_REPO') or DEFAULT_OFT_REPO,
                    help="openvla-oft checkout with the CVLA constants patch (the OFT runtime's)")
    ap.set_defaults(batch=1)
    a = ap.parse_args()
    if a.env not in ENVS:
        raise SystemExit('extract_oft.py covers %s (OFT RoboCasa is not among the probe cells)' % (ENVS,))
    if a.batch < 1 or a.layers < 1:
        raise SystemExit('--batch and --layers must be >= 1')
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ['OFT_REPO'] = str(a.oft_repo)
    run = json.loads(Path(a.run_json).read_text())
    frames = ipc.Frames(a.frames, a.env, a.condition, blank=a.blank_images)
    n = min(frames.n, a.max_frames) if a.max_frames else frames.n
    if n < 1:
        raise SystemExit('no frames in %s' % a.frames)

    import torch
    if not torch.cuda.is_available():
        raise SystemExit('no CUDA GPU: extract_oft.py runs the 7B model on a GPU only')
    import oft_policy as sp
    # the checks the evaluation server makes before serving a checkpoint
    if not sp.is_oft(run):
        raise SystemExit('run %s is model family %r, not OpenVLA-OFT' % (run.get('run_id'), sp.run_family(run)))
    if a.env not in sp.MODES.get(sp.run_mode(run, a.env), ()):
        raise SystemExit('run %s (mode %s) was not trained on %s' % (run.get('run_id'), sp.run_mode(run, a.env), a.env))
    info = sp.read_checkpoint(a.checkpoint)
    problems = sp.checkpoint_problems(info, a.env)
    if problems:
        raise SystemExit('checkpoint problems: %s' % problems)
    side = info['sidecar']
    if side.get('center_crop_eval') is not True:
        raise SystemExit('sidecar center_crop_eval is %r (the evaluation path crops)' % side.get('center_crop_eval'))
    train_condition = sp.run_condition(run)
    if a.condition != train_condition:
        log(warning='prompt table %s differs from the run condition %s (evaluation serves the own condition)'
                    % (a.condition, train_condition))

    ex = OftExtractor(a, frames.cameras)
    log(loaded=str(a.checkpoint), run_id=run.get('run_id'), step=side.get('step'), env=a.env, load_s=ex.load_s,
        merged=ex.m.merged, attention=ex.m.attention, P=ex.P, A=ex.A, layers=ex.layers, frames=n, batch=a.batch,
        blank_images=a.blank_images)
    with torch.inference_mode():
        b0 = frames.batch(0, 1)
        attn = ex.attention_check([b0['images'][c][0] for c in frames.cameras], b0['prompt'][0])
        log(attention_check=attn)
        if not attn['ok']:
            raise SystemExit('ATTENTION CHECK FAILED: the BOS state did not change when the images changed (%s), so '
                             'attention is causal -- this is not the OFT transformers fork (bidirectional '
                             'LlamaSdpaAttention); features would not be the evaluated model\'s. Use the runtime '
                             '/tmp/context-vla-oft-20261006/venv/bin/python.' % json.dumps(attn))
        parity = ex.parity(frames, list(range(min(2, n))))
        log(parity_b1=parity)
        worst = max(p['rel_diff'] for p in parity)
        if worst > PARITY_REL_MAX:
            raise SystemExit('PARITY FAILED: head window differs from predict_action by %.3g (relative) > %g: the '
                             'window is misaligned; no features written' % (worst, PARITY_REL_MAX))

        writer = ipc.FeatureWriter(a.out, n)
        tokens = np.zeros(n, np.int32)
        model_s, loop_start, next_log = 0.0, time.time(), 0
        for s, e in prompt_runs(frames.prompts, a.batch, n):
            b = frames.batch(s, e)
            if any(p != b['prompt'][0] for p in b['prompt']):
                raise RuntimeError('batch %d:%d mixes prompts' % (s, e))
            pv = ex.pixels([[b['images'][c][i] for c in frames.cameras] for i in range(e - s)])
            ids0 = ex.ids(b['prompt'][0], e - s)
            t = time.time()
            hs, patches = ex.forward(pv, ids0)
            feats = ex.features(hs, patches, int(ids0.shape[1]))
            model_s += time.time() - t
            del hs, patches
            for k, v in feats.items():
                writer.add(k, s, v)
            tokens[s:e] = ids0.shape[1]
            if e >= next_log or e == n:
                next_log = e + 500
                el = time.time() - loop_start
                log(frames_done=e, of=n, elapsed_s=round(el, 1), wall_ms_per_frame=round(1000 * el / e, 1),
                    model_ms_per_frame=round(1000 * model_s / e, 1))

    identity = dict(frames.identity(), family=FAMILY, run_id=run.get('run_id'), step=side.get('step'),
                    checkpoint=str(a.checkpoint), train_condition=train_condition)
    extra = {
        'family': FAMILY, 'extractor_sha256': ipc.sha_file(__file__),
        'checkpoint_fingerprint': sp.checkpoint_fingerprint(a.checkpoint),
        'sidecar': {k: side.get(k) for k in ('version', 'env', 'platform', 'run_id', 'condition', 'subset', 'seed',
                                             'step', 'horizon', 'action_dim', 'normalization', 'num_images',
                                             'max_prompt_tokens', 'stats_sha256', 'base', 'oft_commit',
                                             'transformers_fork_commit')},
        'model': {'lora_merged': ex.m.merged, 'attention_classes': ex.m.attention, 'dtype': str(ex.dtype),
                  'autocast': False, 'inference_mode': True, 'eval_mode': True, 'action_head_run': False,
                  'load_path': 'oft_policy.OftModel(step_dir, env, merge=True)',
                  'images': 'resize_with_pad 224 -> 90 %-area center crop -> PrismaticImageProcessor, every camera; '
                            'no JPEG round trip (bundle frames are the release frames)',
                  'prompt_template': 'BOS + In: What action should the robot take to {text}?\\nOut: + 29871'},
        'positions': {'P': ex.P, 'patches_per_camera': ex.per, 'patch_grid': [PATCH_SIDE, PATCH_SIDE],
                      'cameras': list(frames.cameras), 'A': ex.A, 'H': ex.H, 'D': ex.D, 'bos': 0,
                      'image': '1 + 256 c .. 256 (c + 1) for camera c', 'text_pooled': 'P+1 .. P+Lt-2',
                      'head_window': 'P+Lt-1 .. P+Lt+A-2 (29871 position + first A-1 slots)',
                      'sequence_length': 'P + Lt + A + 1', 'Lt': 'prompt tokens incl. BOS and 29871'},
        'layers': {'n_layers': ex.n_layers, 'selected': ex.layers, 'hidden_states_index': [i + 1 for i in ex.layers],
                   'last': 'hidden_states[-1], after the final RMSNorm: the action head input'},
        'prompt_tokens': {'per_frame': tokens.tolist(), 'min': int(tokens.min()), 'max': int(tokens.max()),
                          'unique_prompts': len(set(frames.prompts[:n])), 'example': frames.prompts[0]},
        'attention_check': attn, 'parity_b1': parity,
        'batch': a.batch, 'blank_images': bool(a.blank_images), 'condition': a.condition,
        'train_condition': train_condition, 'frames_used': n,
        'timing': {'load_s': ex.load_s, 'model_s': round(model_s, 1),
                   'model_ms_per_frame': round(1000 * model_s / n, 1), 'loop_s': round(time.time() - loop_start, 1)},
        'runtime': runtime_versions(torch),
        'feature_notes': {
            'h_img': 'F x L x C x 4096: per selected layer, mean over each camera patch positions',
            'h_txt': 'F x L x 4096: per selected layer, mean over the prompt tokens between BOS and 29871',
            'g_img': 'F x 4 x 4096: 2 x 2 quadrant means of the primary camera 16 x 16 patches, last layer',
            'head_act': 'F x H x 4096: head window (H, D, 4096) mean over D; row t = head row t',
            'head_patches': 'F x C x 4096: projector output (before the LLM, text-independent), mean per camera'},
    }
    rec = writer.finish(identity, extra)
    log(done=a.out, features=rec['features'], nonfinite=rec['nonfinite'], wall_s=rec['wall_s'])


if __name__ == '__main__':
    main()
