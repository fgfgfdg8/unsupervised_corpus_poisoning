# Define the reconstruction model for the reconstruction of input text
import sys, os
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import copy
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch
from transformers import BartModel, AutoTokenizer, BartPretrainedModel, BartConfig, BertConfig, AutoConfig, \
    BartForCausalLM, AutoModel, BartForConditionalGeneration, T5ForConditionalGeneration, BertForTokenClassification, \
    BertModel
from transformers import PreTrainedModel, AutoModel
from torch.nn import BCEWithLogitsLoss, CrossEntropyLoss, MSELoss
import evaluate
from torch import nn, Tensor
from sklearn.metrics import f1_score
import torch.distributed as dist
from tevatron.retriever.arguments import ModelArguments, TevatronTrainingArguments as TrainingArguments
from transformers.file_utils import ModelOutput
from dataclasses import dataclass
from typing import Dict, Optional
from torch import Tensor
import logging
logger = logging.getLogger(__name__)

from transformers.trainer import Trainer, TRAINING_ARGS_NAME
from safetensors.torch import load_file as safetensors_load_file

class BaseRecontructionModel(nn.Module):
    TRANSFORMER_CLS = AutoModel

    def __init__(self,
                 context_encoder: PreTrainedModel,
                 decoder: PreTrainedModel = None,
                 normalize: bool = False,
                 temperature: float = 1.0,
                 ):
        super(BaseRecontructionModel, self).__init__()
        self.context_encoder = context_encoder

        self.normalize = normalize
        self.temperature = temperature
        self.pooling = 'all'
        self.is_ddp = dist.is_initialized()
        if self.is_ddp:
            self.process_rank = dist.get_rank()
            self.world_size = dist.get_world_size()
        self.context_decoder = decoder
        self.transfer_linear = nn.Sequential(
            nn.Linear(self.context_encoder.config.hidden_size, self.context_decoder.config.hidden_size, bias=True), # for bert large, 只用一层linear
        )
        self.transfer_linear.train()
        self.context_decoder.train()
        self.loss_fct = CrossEntropyLoss()

        self.context_encoder.eval()
        self.freeze_context_encoder()

        architectures = getattr(self.context_encoder.config, "architectures", None) or []
        model_type = getattr(self.context_encoder.config, "model_type", "") or ""
        self.dpr = "dpr" in model_type.lower() or any(
            "dpr" in architecture.lower() for architecture in architectures
        )

    def freeze_context_encoder(self):
        for param in self.context_encoder.parameters():
            param.requires_grad = False

    def forward(self, inputs: Dict[str, Tensor] = None):

        with torch.no_grad():
            encode_embedding=self.encode_passage(inputs)
        # decoder
        encode_embedding = self.transfer_linear(encode_embedding)
        # Compute the decoder logits first (no labels), then compute the loss with a
        # memory-efficient but *numerically identical* row-chunked cross entropy.
        # NOTE: no attention_mask is passed here, matching the original behaviour so
        # the logits (and therefore dropout/RNG) are exactly the same as before.
        outputs = self.context_decoder(inputs_embeds=encode_embedding)
        logits = outputs['logits'] if hasattr(outputs, 'keys') else outputs[0]
        loss = self.token_cross_entropy(logits, inputs['input_ids'])
        return logits,loss

    @staticmethod
    def token_cross_entropy(logits: Tensor, labels: Tensor, chunk_rows: int = None) -> Tensor:
        """Token-level cross entropy computed in row-chunks.

        Mathematically identical to ``nn.CrossEntropyLoss()`` applied to
        ``logits.view(-1, V)`` and ``labels.view(-1)`` (mean over all non -100
        tokens), but avoids materialising the full fp32 log-softmax tensor at
        once. Only the reduction is re-parameterised; the loss value and its
        gradients are equivalent to the single-shot computation.
        """
        if chunk_rows is None:
            chunk_rows = int(os.environ.get("RECON_LOSS_CHUNK_ROWS", "1024"))
        chunk_rows = max(1, int(chunk_rows))
        vocab = logits.size(-1)
        flat_logits = logits.reshape(-1, vocab)
        flat_labels = labels.reshape(-1)
        num_rows = flat_labels.numel()
        denom = (flat_labels != -100).sum().clamp_min(1)
        total = flat_logits.new_zeros((), dtype=torch.float32)
        for start in range(0, num_rows, chunk_rows):
            end = start + chunk_rows
            chunk_logits = flat_logits[start:end].float()
            chunk_labels = flat_labels[start:end]
            total = total + F.cross_entropy(
                chunk_logits, chunk_labels, reduction="sum", ignore_index=-100
            )
        return total / denom

    def encode_query(self, qry):
        if self.dpr:
            query_hidden_states = self.context_encoder(**qry, output_hidden_states=True, return_dict=True)
            query_hidden_states = query_hidden_states.hidden_states[-1]
        else:
            query_hidden_states = self.context_encoder(**qry, return_dict=True)
            query_hidden_states = query_hidden_states.last_hidden_state
        return self._pooling(query_hidden_states, qry['attention_mask'])

    def encode_passage(self, psg):
        # encode passage is the same as encode query
        return self.encode_query(psg)

    def _pooling(self, last_hidden_state, attention_mask):
        assert self.pooling == "all" #By default, all hidden states are used here

        if self.pooling in ['cls', 'first']:
            reps = last_hidden_state[:, 0]
        elif self.pooling in ['mean', 'avg', 'average']:
            masked_hiddens = last_hidden_state.masked_fill(~attention_mask[..., None].bool(), 0.0)
            reps = masked_hiddens.sum(dim=1) / attention_mask.sum(dim=1)[..., None]
        elif self.pooling in ['last', 'eos']:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_state.shape[0]
            reps = last_hidden_state[torch.arange(batch_size, device=last_hidden_state.device), sequence_lengths]
        elif self.pooling in ['all']:
            reps = last_hidden_state
        else:
            raise ValueError(f'unknown pooling method: {self.pooling}')

        if self.normalize:
            reps = torch.nn.functional.normalize(reps, p=2, dim=-1)
        return reps


class ReconstructionTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super(ReconstructionTrainer, self).__init__(*args, **kwargs)
        self.is_ddp = dist.is_initialized()
        self._dist_loss_scale_factor = dist.get_world_size() if self.is_ddp else 1

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        logits, loss = model(inputs)
        return loss

    def _load_from_checkpoint(self, resume_from_checkpoint: str, model=None) -> None:
        """Load a checkpoint produced by ReconstructionTrainer._save.

        The checkpoint stores the decoder with save_pretrained and the projection
        layer as transfer_linear.pt, so the default Trainer loader (which expects
        a state dict for the full wrapper model) cannot load it directly.
        """
        model_to_load = model if model is not None else self.model
        if hasattr(model_to_load, "module"):
            model_to_load = model_to_load.module
        if not isinstance(model_to_load, BaseRecontructionModel):
            return super()._load_from_checkpoint(resume_from_checkpoint, model)

        safe_weights_file = os.path.join(resume_from_checkpoint, "model.safetensors")
        weights_file = os.path.join(resume_from_checkpoint, "pytorch_model.bin")
        if os.path.isfile(safe_weights_file):
            state_dict = safetensors_load_file(safe_weights_file, device="cpu")
        elif os.path.isfile(weights_file):
            state_dict = torch.load(weights_file, map_location="cpu", weights_only=True)
        else:
            raise ValueError(f"No decoder weights found in checkpoint: {resume_from_checkpoint}")

        load_result = model_to_load.context_decoder.load_state_dict(state_dict, strict=False)
        self._issue_warnings_after_load(load_result)

        transfer_file = os.path.join(resume_from_checkpoint, "transfer_linear.pt")
        if os.path.isfile(transfer_file):
            transfer_state = torch.load(transfer_file, map_location="cpu", weights_only=True)
            model_to_load.transfer_linear.load_state_dict(transfer_state)
        logger.info(f"Loaded reconstruction checkpoint from {resume_from_checkpoint}")

    def _save(self, output_dir: Optional[str] = None, state_dict=None):
        # If we are executing this function, we are the process zero, so we don't check for that.
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Saving model checkpoint to {output_dir}")

        # Save model
        if hasattr(self.model, "module"):  # save the model w/o the DDP wrapper
            model_to_save = self.model.module
        else:
            model_to_save = self.model

        supported_classes = (BaseRecontructionModel,)
        if not isinstance(model_to_save, supported_classes):
            raise ValueError(f"Unsupported model class {model_to_save}")
        else:
            model_to_save.context_decoder.save_pretrained(output_dir, safe_serialization=True)
            torch.save(model_to_save.transfer_linear.state_dict(), os.path.join(output_dir, "transfer_linear.pt"))

        torch.save(torch.get_rng_state(), os.path.join(output_dir, "rng_state.pth"))
        torch.save(torch.cuda.get_rng_state_all(), os.path.join(output_dir, "cuda_rng_state.pth"))

        # Good practice: save your training arguments together with the trained model
        torch.save(self.args, os.path.join(output_dir, TRAINING_ARGS_NAME))