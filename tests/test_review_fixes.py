"""Behaviours where the port once differed from the R package, each checked against R's result."""

import gzip
import importlib
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from sirat import backgroundSequences, getQualityProfile, makeDesign, scanFasta, simBulk, simFASTQ, simTPM
from sirat._rstats import set_seed

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden", "data")
TOY = os.path.join(DATA, "toy.fa")
baselineTx = importlib.import_module("sirat.baselineTx")


def toy_baseline(genes):
    ids = [x.split("|")[0] for x in scanFasta(TOY)["TranscriptID"]]
    return pd.DataFrame({"TranscriptID": ids, "GeneID": genes, "Baseline": [1.0, 2, 3, 4]})


def test_simFASTQ_stops_like_R_when_design_genes_are_not_FASTA_genes(tmp_path):
    set_seed(1)
    s = simTPM(toy_baseline(["G0", "G0", "G1", "G1"]), ["x", "y"], de=dict(DTE=dict(prop=1)), library_size=300)
    with pytest.raises(ValueError, match="NAs are not allowed in subscripted assignments"):
        simFASTQ(s, TOY, str(tmp_path / "fq"))


def test_getQualityProfile_returns_a_copy():
    before = getQualityProfile("novaseqx-150")
    p = getQualityProfile("novaseqx-150")
    p.adapter = "nextera"
    p.name = "mine"
    again = getQualityProfile("novaseqx-150")
    assert again.adapter == before.adapter and again.name == before.name


def test_readQuant_follows_symlinks_and_skips_hidden_directories(tmp_path):
    q = os.path.join(DATA, "quant", os.listdir(os.path.join(DATA, "quant"))[0], "quant.sf")
    os.makedirs(tmp_path / "real" / "s1")
    shutil.copy(q, tmp_path / "real" / "s1" / "quant.sf")
    os.makedirs(tmp_path / "top")
    os.symlink(tmp_path / "real" / "s1", tmp_path / "top" / "s1")
    assert baselineTx._readQuant(str(tmp_path / "top"))["reads"].shape[1] == 1
    for d in ["a", ".old/a"]:
        os.makedirs(tmp_path / "hd" / d)
        shutil.copy(q, tmp_path / "hd" / d / "quant.sf")
    assert baselineTx._readQuant(str(tmp_path / "hd"))["reads"].shape[1] == 1


def test_paths_starting_with_tilde_are_expanded():
    rel = os.path.relpath(TOY, os.path.expanduser("~"))
    assert len(scanFasta("~/" + rel)) == 4


def test_simBulk_takes_an_unnamed_series(tmp_path):
    r = simBulk(TOY, pd.Series([1.0, 2, 3, 4]), str(tmp_path / "x"), library_size=100)
    assert len(r) == 4


def test_backgroundSequences_takes_a_double_segment_length(tmp_path):
    cache = str(tmp_path / "cache")
    shutil.copytree(os.path.join(DATA, "bg-cache"), cache)
    genome = os.path.join(DATA, "toy-genome.fa")
    a, b = str(tmp_path / "a.fa.gz"), str(tmp_path / "b.fa.gz")
    backgroundSequences(genome, a, release="T2", segments=3, segment_length=400, cache=cache)
    backgroundSequences(genome, b, release="T2", segments=3, segment_length=400.0, cache=cache)
    with gzip.open(a, "rb") as x, gzip.open(b, "rb") as y:
        assert x.read() == y.read()


def test_baseline_rows_without_a_gene_are_left_out_of_the_design():
    set_seed(1)
    d = makeDesign(toy_baseline(["g1", "g1", None, None]), ["x", "y"], dict(DTE=dict(prop=1)))
    assert list(d["GeneID"]) == ["g1"] and d["lfc"].tolist() == [1.0]


def test_an_isoform_list_may_end_with_a_semicolon():
    b = toy_baseline(["g1", "g1", "g2", "g2"])
    t = list(b["TranscriptID"])
    dt = pd.DataFrame({"GeneID": ["g1"], "level": "y", "case": "DTU", "lfc": [1.0], "isoform": [t[1] + ";"]})
    set_seed(1)
    r = simTPM(b, ["x", "y"], de=dt)
    assert np.allclose(r.lfcVsFirst["y"].to_numpy(), [-0.7369656, 0.2630344, 0, 0], atol=1e-7)


def test_a_None_element_of_a_de_case_gives_Rs_error():
    with pytest.raises(ValueError, match=r"de\$DTE\$lfc must be a single positive number"):
        makeDesign(toy_baseline(["g1", "g1", "g2", "g2"]), ["x", "y"], dict(DTE=dict(prop=0.5, lfc=None)))
    with pytest.raises(ValueError, match=r"de\$DTE\$dist must be one of"):
        makeDesign(toy_baseline(["g1", "g1", "g2", "g2"]), ["x", "y"], dict(DTE=dict(prop=0.5, dist=None)))


def test_a_users_own_part_file_is_left_alone(tmp_path):
    p = str(tmp_path / "b2")
    with open(p + "_R1.fastq.gz.part", "w") as fh:
        fh.write("mine\n")
    simBulk(TOY, [1.0, 1, 1, 1], p, library_size=1000)
    with open(p + "_R1.fastq.gz.part") as fh:
        assert fh.read() == "mine\n"
    assert sorted(f for f in os.listdir(tmp_path) if f.endswith(".part")) == ["b2_R1.fastq.gz.part"]


def test_a_failed_download_leaves_no_file_behind_and_says_what_failed(tmp_path):
    gencode = importlib.import_module("sirat.gencode")
    src = tmp_path / "src.txt"
    src.write_text("a\nb\n")
    dest = str(tmp_path / "got.txt")
    gencode._download(src.as_uri(), dest)
    with open(dest) as fh:
        assert fh.read() == "a\nb\n"
    bad = str(tmp_path / "bad.txt")
    with pytest.raises(Exception, match="cannot download .*missing.txt"):
        gencode._download((tmp_path / "missing.txt").as_uri(), bad)
    assert not os.path.exists(bad)
    assert not [f for f in os.listdir(tmp_path) if f.endswith(".part")]
