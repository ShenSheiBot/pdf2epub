from types import SimpleNamespace as N
from unittest.mock import MagicMock, patch
import fitz
import pytest
from PIL import Image
from pdf2epub.ocr.backends.vllm import OCRClient
from pdf2epub.ocr_backends import ocr_pdf_chunk_vllm

def client_with(response):
    client = OCRClient.__new__(OCRClient)
    client.client = MagicMock()
    client.client.messages.stream.return_value.__enter__.return_value.get_final_message.return_value = response
    client.anthropic_model = 'test-model'
    client.anthropic_max_tokens = 4096
    return client

def test_thinking_and_multiple_text_blocks_are_read():
    client=client_with(N(content=[N(type='thinking'),N(type='text',text='first'),N(type='text',text='second')],stop_reason='end_turn'))
    assert client.ocr_anthropic(Image.new('RGB',(1,1)),'ocr') == 'firstsecond'

@pytest.mark.parametrize('reason,blocks', [('max_tokens',[N(type='text',text='partial')]),('end_turn',[N(type='thinking')])])
def test_incomplete_response_raises(reason,blocks):
    client=client_with(N(content=blocks,stop_reason=reason))
    with pytest.raises(RuntimeError):client.ocr_anthropic(Image.new('RGB',(1,1)),'ocr')

def test_provider_failure_reaches_page_caller():
    doc=fitz.open();doc.new_page();data=doc.tobytes();doc.close()
    client=MagicMock();client.ocr.side_effect=RuntimeError('provider unavailable')
    with patch('pdf2epub.ocr.backends.vllm.init_client',return_value=client):
        with pytest.raises(RuntimeError,match='provider unavailable'):
            ocr_pdf_chunk_vllm(data,{},'page1',max_retries=1)
