# Copyright (c) OpenMMLab. All rights reserved.
import pytest
import torch


@pytest.fixture
def arcface_random_weights(monkeypatch):
    """Random weights instead of the released ArcFace IR-SE50 weights.

    IDLossModel downloads them from download.openxlab.org.cn, which no longer
    exists; the tests check the loss computation, not the weights.
    """
    from mmagic.models.editors.arcface.model_irse import Backbone

    def load_state_dict_from_url(*args, **kwargs):
        return Backbone(
            input_size=112, num_layers=50, drop_ratio=0.6,
            mode='ir_se').state_dict()

    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url',
                        load_state_dict_from_url)
