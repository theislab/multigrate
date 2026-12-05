import numpy as np
import pytest
import torch

from multigrate.model._multivae import MultiVAE

COVARIATES = [
    pytest.param(None, None, id="none"),
    pytest.param(None, ["cont1"], id="cont_only"),
    pytest.param(["batch"], None, id="cat_only"),
]


def _setup(adata, cat_keys, cont_keys):
    MultiVAE.setup_anndata(
        adata,
        size_factor_key="size_factor",
        categorical_covariate_keys=cat_keys,
        continuous_covariate_keys=cont_keys,
    )
    return adata


@pytest.mark.parametrize("cat_keys,cont_keys", COVARIATES)
def test_load_and_query_with_missing_covariates(tmp_path, multivae_adata_2mod, assert_imputed, cat_keys, cont_keys):
    adata = _setup(multivae_adata_2mod.copy(), cat_keys, cont_keys)
    model = MultiVAE(adata)
    model.train(max_epochs=1, batch_size=8)

    model.save(tmp_path / "model")
    loaded = MultiVAE.load(tmp_path / "model", adata=adata)
    loaded.impute(adata, batch_size=8)
    assert_imputed(adata)

    query = multivae_adata_2mod.copy()
    query_model = MultiVAE.load_query_data(query, model, freeze=False)
    query_model.train(max_epochs=1, batch_size=8)
    query_model.impute(query, batch_size=8)
    assert_imputed(query)


@pytest.mark.parametrize("cat_keys,cont_keys", COVARIATES)
def test_unknown_ignore_covariates_raises_value_error(multivae_adata_2mod, cat_keys, cont_keys):
    adata = _setup(multivae_adata_2mod.copy(), cat_keys, cont_keys)
    with pytest.raises(ValueError, match="Unknown covariate"):
        MultiVAE(adata, ignore_covariates=["nope"])


def test_integrate_on_without_categorical_covariates_raises_value_error(multivae_adata_2mod):
    adata = _setup(multivae_adata_2mod.copy(), None, ["cont1"])
    with pytest.raises(ValueError, match="Cannot integrate on"):
        MultiVAE(adata, integrate_on="batch")


@pytest.mark.parametrize("cat_keys,cont_keys", COVARIATES)
def test_frozen_query_without_new_categories_raises_value_error(multivae_adata_2mod, cat_keys, cont_keys):
    adata = _setup(multivae_adata_2mod.copy(), cat_keys, cont_keys)
    model = MultiVAE(adata)
    model.train(max_epochs=1, batch_size=8)

    query_model = MultiVAE.load_query_data(multivae_adata_2mod.copy(), model)
    with pytest.raises(ValueError, match="Nothing to train"):
        query_model.train(max_epochs=1, batch_size=8)


def test_frozen_query_without_conditioning_raises_value_error(multivae_adata_2mod):
    adata = _setup(multivae_adata_2mod.copy(), ["batch"], None)
    model = MultiVAE(adata, condition_encoders=False, condition_decoders=False)
    model.train(max_epochs=1, batch_size=8)

    query = multivae_adata_2mod.copy()
    query.obs["batch"] = "b_new"
    query_model = MultiVAE.load_query_data(query, model)
    with pytest.raises(ValueError, match="Nothing to train"):
        query_model.train(max_epochs=1, batch_size=8)


@pytest.mark.parametrize("cat_keys,cont_keys", COVARIATES)
def test_frozen_query_without_new_categories_imputes_like_reference(
    multivae_adata_2mod, assert_imputed, cat_keys, cont_keys
):
    adata = _setup(multivae_adata_2mod.copy(), cat_keys, cont_keys)
    model = MultiVAE(adata)
    model.train(max_epochs=1, batch_size=8)
    torch.manual_seed(0)  # `impute` samples the latent, so both calls need the same noise
    model.impute(adata, batch_size=8)

    query = multivae_adata_2mod.copy()
    query_model = MultiVAE.load_query_data(query, model)
    assert query_model.is_trained_
    torch.manual_seed(0)
    query_model.impute(query, batch_size=8)
    assert_imputed(query)
    np.testing.assert_allclose(query.obsm["imputed_modality_1"], adata.obsm["imputed_modality_1"], rtol=1e-5, atol=1e-6)


def test_frozen_query_of_untrained_reference_is_not_trained(multivae_adata_2mod):
    adata = _setup(multivae_adata_2mod.copy(), ["batch"], None)
    model = MultiVAE(adata)

    query_model = MultiVAE.load_query_data(multivae_adata_2mod.copy(), model)
    assert not query_model.is_trained_


def test_frozen_query_with_new_category_trains(multivae_adata_2mod):
    adata = _setup(multivae_adata_2mod.copy(), ["batch"], None)
    model = MultiVAE(adata)
    model.train(max_epochs=1, batch_size=8)

    query = multivae_adata_2mod.copy()
    query.obs["batch"] = "b_new"
    query_model = MultiVAE.load_query_data(query, model)
    assert not query_model.is_trained_
    query_model.train(max_epochs=1, batch_size=8)
    assert query_model.is_trained
