import subprocess
from unittest.mock import patch
import pytest
from pdf2epub.core.whole.model_factory import _load_codex_openai_provider

def configured(tmp_path,extra):
    p=tmp_path/'provider.toml'
    p.write_text('model_provider="proxy"\n[model_providers.proxy]\nbase_url="https://example.invalid/v1"\n'+extra)
    return {'config_path':str(p)}

def test_command_auth_uses_declared_helper(tmp_path):
    cfg=configured(tmp_path,'[model_providers.proxy.auth]\ncommand="/credential-helper"\nargs=["--audience","model"]\ntimeout_ms=1500\n')
    with patch('subprocess.run',return_value=subprocess.CompletedProcess([],0,' token\n','')) as run:
        assert _load_codex_openai_provider(cfg)=={'api_key':'token','base_url':'https://example.invalid/v1'}
    args,kw=run.call_args
    assert args[0]==['/credential-helper','--audience','model']
    assert kw['stdin']==subprocess.DEVNULL and kw['timeout']==1.5

@pytest.mark.parametrize('result',[subprocess.CompletedProcess([],1,'sensitive','sensitive'),subprocess.CompletedProcess([],0,' \n','')])
def test_helper_failure_is_reported_without_output(tmp_path,result):
    cfg=configured(tmp_path,'[model_providers.proxy.auth]\ncommand="/credential-helper"\n')
    with patch('subprocess.run',return_value=result):
        with pytest.raises(ValueError) as exc:_load_codex_openai_provider(cfg)
    assert 'sensitive' not in str(exc.value)

def test_helper_timeout_is_reported_without_command_output(tmp_path):
    cfg=configured(tmp_path,'[model_providers.proxy.auth]\ncommand="/credential-helper"\n')
    with patch('subprocess.run',side_effect=subprocess.TimeoutExpired('sensitive',5,output='sensitive')):
        with pytest.raises(ValueError) as exc:_load_codex_openai_provider(cfg)
    assert 'sensitive' not in str(exc.value)
