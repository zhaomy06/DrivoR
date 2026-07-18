from typing import Any, List, Dict, Union, Optional, cast

import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import pytorch_lightning as pl
import os
from pathlib import Path
import pickle
from .drivor_model import DrivoRModel
from navsim.agents.abstract_agent import AbstractAgent
from navsim.planning.training.dataset import load_feature_target_from_pickle
from navsim.planning.training.abstract_feature_target_builder import AbstractFeatureBuilder, AbstractTargetBuilder
from pytorch_lightning.callbacks import ModelCheckpoint, ProgressBar, LearningRateMonitor
from navsim.common.dataloader import MetricCacheLoader
from navsim.common.dataclasses import SensorConfig
from .drivor_features import DrivoRTargetBuilder
from .drivor_features import DrivoRFeatureBuilder
import sys
from omegaconf import DictConfig, OmegaConf
import math

class LitProgressBar(ProgressBar):

    def __init__(self):
        super().__init__()
        self._enabled = True

    def disable(self) -> None:
        self._enabled = False

    def enable(self) -> None:
        self._enabled = True

    def on_train_batch_end(
            self,
            trainer: "pl.Trainer",
            pl_module: "pl.LightningModule",
            outputs: Any,
            batch: Any,
            batch_idx: int,
    ) -> None:
        super().on_train_batch_end(trainer, pl_module, outputs, batch, batch_idx)
        if self._enabled and batch_idx % 100 == 0:
            print(f"Epoch {trainer.current_epoch} - train {batch_idx} / {self.total_train_batches} - {self.get_metrics(trainer, pl_module)}")

    def on_validation_batch_end(
            self,
            trainer: "pl.Trainer",
            pl_module: "pl.LightningModule",
            outputs: Any,
            batch: Any,
            batch_idx: int,
            dataloader_idx: int = 0,
    ) -> None:
        super().on_validation_batch_end(trainer, pl_module, outputs, batch, batch_idx, dataloader_idx)
        if self._enabled and batch_idx % 100 == 0:
            print(f"Epoch {trainer.current_epoch} - val {batch_idx} / {self.total_val_batches_current_dataloader} - {self.get_metrics(trainer, pl_module)}")

    def on_train_epoch_end(self, trainer: "pl.Trainer", pl_module: "pl.LightningModule") -> None:
        super().on_train_epoch_end(trainer, pl_module)
        metrics = self.get_metrics(trainer, pl_module)
        def format_metric(value: Any) -> str:
            try:
                return f"{value:.3f}"
            except (TypeError, ValueError):
                return str(value)

        train_metrics = dict()
        val_metrics = dict()
        other_metrics = dict()
        for k,v in metrics.items():
            if "train/" in k:
                train_metrics[k]=v
            elif "val/" in k:
                val_metrics[k]=v
            else:
                other_metrics[k]=v
        print(f"\n###########  Epoch {trainer.current_epoch} ##########")
        for k,v in train_metrics.items():
            print(f"{k},{format_metric(v)}")
        for k,v in val_metrics.items():
            print(f"{k},{format_metric(v)}")
        for k,v in other_metrics.items():
            print(f"{k},{format_metric(v)}")
        print(f"###########\n")


def _get_train_metric_cache_path() -> Path:
    configured_path = os.getenv("NAVSIM_TRAIN_METRIC_CACHE_PATH")
    if configured_path is not None:
        return Path(configured_path)
    return Path(os.environ["NAVSIM_EXP_ROOT"]) / "train_metric_cache"

class DrivoRAgent(AbstractAgent):
    def __init__(
            self,
            config,
            lr_args: dict,
        checkpoint_path: Optional[str] = None,
        loss: Optional[nn.Module] = None,
            progress_bar: bool = True,
        scheduler_args: Optional[DictConfig] = None,
            batch_size: int = 64,
            num_gpus: int = 1,
        checkpoint_dir: Optional[str] = None,
            checkpoint_every_n_epochs: int = 0,
    ):
        super().__init__()
        self._config = config
        self._lr_args = lr_args
        self._checkpoint_path = checkpoint_path or ""
        self.progress_bar = progress_bar
        self.scheduler_args = scheduler_args
        self.batch_size = batch_size
        self.num_gpus = num_gpus
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every_n_epochs = checkpoint_every_n_epochs


        cache_data=False

        if not cache_data:
            self._drivor_model = DrivoRModel(config)

        if not cache_data and self._checkpoint_path == "": # only for training
            self.bce_logit_loss = nn.BCEWithLogitsLoss()
            self.b2d = config.b2d

            self.ray=True

            if self.ray:
                from navsim.planning.utils.multithreading.worker_ray_no_torch import RayDistributedNoTorch
                from nuplan.planning.utils.multithreading.worker_utils import worker_map
                ray_cluster_threads = int(os.getenv("NAVSIM_RAY_THREADS", "8"))
                ray_threads_per_rank = int(
                    os.getenv(
                        "NAVSIM_RAY_THREADS_PER_RANK",
                        str(max(1, ray_cluster_threads // max(1, self.num_gpus))),
                    )
                )
                self.worker = RayDistributedNoTorch(
                    threads_per_node=ray_threads_per_rank,
                    cluster_threads_per_node=ray_cluster_threads,
                )
                self.worker_map=worker_map


            from .score_module.compute_navsim_score import get_scores

            metric_cache = MetricCacheLoader(_get_train_metric_cache_path())
            try:
                # add synthetic metric_cache
                synthetic_cache_root = Path(os.environ["NAVSIM_EXP_ROOT"])
                metric_cache_synthetic_0 = MetricCacheLoader(synthetic_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-0")
                metric_cache_synthetic_1 = MetricCacheLoader(synthetic_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-1")
                metric_cache_synthetic_2 = MetricCacheLoader(synthetic_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-2")
                metric_cache_synthetic_3 = MetricCacheLoader(synthetic_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-3")
                metric_cache_synthetic_4 = MetricCacheLoader(synthetic_cache_root / "train_metric_synthetic_reaction_pdm_v1.0-4")

                self.train_metric_cache_paths_synthetic = metric_cache_synthetic_0.metric_cache_paths
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_0.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_1.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_2.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_3.metric_cache_paths)
                self.train_metric_cache_paths_synthetic.update(metric_cache_synthetic_4.metric_cache_paths)

                self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
            except:
                self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic = None

            self.test_metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
            self.train_metric_cache_paths = metric_cache.metric_cache_paths
            self.test_metric_cache_paths = metric_cache.metric_cache_paths

            self.get_scores = get_scores

            self.loss = loss
            


    def name(self) -> str:
        """Inherited, see superclass."""
        return self.__class__.__name__

    def initialize(self) -> None:
        """Inherited, see superclass."""

        if self._checkpoint_path != "":
            if torch.cuda.is_available():
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path)["state_dict"]
            else:
                state_dict: Dict[str, Any] = torch.load(self._checkpoint_path, map_location=torch.device("cpu"))[
                    "state_dict"]
            self.load_state_dict({k.replace("agent._drivor_model", "_drivor_model"): v for k, v in state_dict.items()})

    def get_sensor_config(self) -> SensorConfig:
        """Inherited, see superclass."""
        # return SensorConfig(
        #     cam_f0=[3],
        #     cam_l0=[3],
        #     cam_l1=[],
        #     cam_l2=[],
        #     cam_r0=[3],
        #     cam_r1=[],
        #     cam_r2=[],
        #     cam_b0=[3],
        #     lidar_pc=[],
        # )
        return SensorConfig(
            cam_f0=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_f0"])),
            cam_l0=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_l0"])),
            cam_l1=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_l1"])),
            cam_l2=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_l2"])),
            cam_r0=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_r0"])),
            cam_r1=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_r1"])),
            cam_r2=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_r2"])),
            cam_b0=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["cam_b0"])),
            lidar_pc=cast(Union[bool, List[int]], OmegaConf.to_object(self._config["lidar_pc"])),
        )
    
    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [DrivoRTargetBuilder(config=self._config)]

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [DrivoRFeatureBuilder(config=self._config)]

    def forward(self, features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return self._drivor_model(features)

    def compute_score(self, targets, proposals, test=True):
        if self.training:
            metric_cache_paths = self.train_metric_cache_paths
            metric_cache_paths_synthetic = self.train_metric_cache_paths_synthetic
        else:
            metric_cache_paths = self.test_metric_cache_paths
            metric_cache_paths_synthetic = self.test_metric_cache_paths_synthetic

        def resolve_metric_cache_path(token: str) -> Path:
            if token in metric_cache_paths:
                return metric_cache_paths[token]
            if metric_cache_paths_synthetic is None:
                raise KeyError(f"Metric cache is missing token: {token}")
            return metric_cache_paths_synthetic[token]

        target_trajectory = targets["trajectory"]
        proposals=proposals.detach()

        
        data_points = [
            {
                "token": resolve_metric_cache_path(token),
                "poses": poses,
                "test": test
            }
            for token, poses in zip(targets["token"], proposals.cpu().numpy())
        ]

        if self.ray:
            all_res = self.worker_map(self.worker, self.get_scores, data_points)
        else:
            all_res = self.get_scores(data_points)

        target_scores = torch.FloatTensor(np.stack([res[0] for res in all_res])).to(proposals.device)

        final_scores = target_scores[:, :, -1]

        best_scores = torch.amax(final_scores, dim=-1)

        if test:
            l2_2s = torch.linalg.norm(proposals[:, 0] - target_trajectory, dim=-1)[:, :4]

            return final_scores[:, 0].mean(), best_scores.mean(), final_scores, l2_2s.mean(), target_scores[:, 0]
        else:
            key_agent_corners = torch.FloatTensor(np.stack([res[1] for res in all_res])).to(proposals.device)

            key_agent_labels = torch.BoolTensor(np.stack([res[2] for res in all_res])).to(proposals.device)

            all_ego_areas = torch.BoolTensor(np.stack([res[3] for res in all_res])).to(proposals.device)

            return final_scores, best_scores, target_scores, key_agent_corners, key_agent_labels, all_ego_areas

    def compute_loss(
            self,
            features: Dict[str, torch.Tensor],
            targets: Dict[str, torch.Tensor],
            predictions: Dict[str, torch.Tensor],
    ) -> Any:
        if self.loss is None:
            raise RuntimeError("DrivoR loss is not configured")
        return self.loss(targets, predictions, self._config, self.compute_score)

    def get_optimizers(self) -> Any:

        global_batchsize = self.batch_size * self.num_gpus
        if self._lr_args["name"] == "Adam":
            lr = self._lr_args["base_lr"] * math.sqrt(global_batchsize / self._lr_args["base_batch_size"])
            optimizer = torch.optim.Adam(self._drivor_model.parameters(), lr=lr)
        elif self._lr_args["name"] == "AdamW":
            lr = self._lr_args["base_lr"] * math.sqrt(global_batchsize / self._lr_args["base_batch_size"])
            optimizer = torch.optim.AdamW(self._drivor_model.parameters(), lr=lr)
        else:
            raise NotImplementedError

        if self.scheduler_args is not None:

            T_max = int(math.ceil(self.scheduler_args.dataset_size / global_batchsize) *  self.scheduler_args.num_epochs)

            # classic cosine
            # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            #     optimizer,
            #     T_max=T_max, 
            #     eta_min=0.0, last_epoch=-1
            # )

            # Ramp + cosine
            T_max_ramp = int(T_max * 0.1)
            scheduler_ramp = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-6, total_iters=T_max_ramp)
            T_max_cosine = T_max - T_max_ramp
            scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=T_max_cosine, 
                eta_min=0.0, last_epoch=-1
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[scheduler_ramp, scheduler_cosine],
                milestones=[T_max_ramp],
            )           

            return [optimizer], [{"scheduler": scheduler, "interval": "step"}]
        
        else:
            return [optimizer]

    def get_training_callbacks(self) -> List[pl.Callback]:

        checkpoint_cb_best = ModelCheckpoint(save_top_k=1,
                                        monitor='val/score_epoch',
                                        filename='best-{epoch}-{step}',
                                        mode="max",
                                        dirpath=self.checkpoint_dir,
                                        )
        
        checkpoint_kwargs = {
            "save_last": True,
            "dirpath": self.checkpoint_dir,
        }
        if self.checkpoint_every_n_epochs > 0:
            checkpoint_kwargs.update(
                save_top_k=-1,
                every_n_epochs=self.checkpoint_every_n_epochs,
                filename="epoch-{epoch:02d}",
                auto_insert_metric_name=False,
            )
        checkpoint_cb = ModelCheckpoint(**checkpoint_kwargs)

        lr_monitor = LearningRateMonitor(logging_interval="step", 
                                            log_momentum=False,
                                            log_weight_decay=False)
        
        if self.progress_bar:
            return [checkpoint_cb_best, checkpoint_cb, lr_monitor]
        else:
            progress_bar = LitProgressBar()
            return [checkpoint_cb_best, checkpoint_cb, progress_bar, lr_monitor]
