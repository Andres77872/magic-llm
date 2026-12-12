import asyncio
import json
import os
import time

import pytest

from magic_llm.exception.ChatException import ToolOutputLimitError
from magic_llm.util.python_executor import PythonExecutor


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['subprocess','restricted_builtins','in_process'])
async def test_async_python_preserves_stdout_and_sync_error_contract(mode):
    executor=PythonExecutor(safety_mode=mode,max_output_chars=100)
    assert await executor.execute_async('print(2 * 7)')=='14\n'
    # A successful program may itself print JSON containing an error field.
    assert json.loads(await executor.execute_async('print(\'{"error":"data"}\')'))=={'error':'data'}
    with pytest.raises((RuntimeError,ZeroDivisionError),match='division by zero'):
        await executor.execute_async('1 / 0')
    assert 'division by zero' in json.loads(executor('1 / 0'))['error']


@pytest.mark.asyncio
@pytest.mark.parametrize('cancel',[True,False])
async def test_async_python_timeout_or_cancel_reaps_owned_subprocess(tmp_path,cancel):
    pidfile=tmp_path/'child.pid'
    executor=PythonExecutor(timeout=10 if cancel else .2)
    code=f'from pathlib import Path\nimport os,time\nPath({str(pidfile)!r}).write_text(str(os.getpid()))\ntime.sleep(10)'
    task=asyncio.create_task(executor.execute_async(code))
    for _ in range(100):
        if pidfile.exists(): break
        await asyncio.sleep(.005)
    else:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        pytest.fail('child did not start')
    pid=int(pidfile.read_text())
    if cancel:task.cancel()
    started=time.monotonic()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await asyncio.wait_for(task,2)
    assert time.monotonic()-started < 1, 'cleanup must finish before the outer test timeout'
    with pytest.raises(ProcessLookupError):os.kill(pid,0)


@pytest.mark.asyncio
async def test_async_python_parallel_output_and_output_limit_are_isolated():
    executor=PythonExecutor(max_output_chars=4)
    outputs=await asyncio.gather(executor.execute_async('print("abcdef")'),executor.execute_async('print(12)'),
                                 return_exceptions=True)
    assert isinstance(outputs[0],ToolOutputLimitError)
    assert (outputs[0].output_chars,outputs[0].limit_chars)==(7,4)
    assert outputs[1]=='12\n'


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['subprocess','restricted_builtins','in_process'])
async def test_python_output_over_its_limit_is_an_error_never_a_cut(mode):
    executor=PythonExecutor(safety_mode=mode,max_output_chars=50)
    with pytest.raises(ToolOutputLimitError,match='1001 characters, over its 50-character limit'):
        await executor.execute_async('print("x" * 1000)')
    # The synchronous call keeps its JSON-error contract, with the sizes.
    error=json.loads(executor('print("x" * 1000)'))
    assert (error['type'],error['output_chars'],error['limit_chars'])==('ToolOutputLimitError',1001,50)
    assert 'x'*20 not in error['error']


@pytest.mark.asyncio
@pytest.mark.parametrize('mode',['subprocess','in_process'])
async def test_python_preview_is_labelled_with_sizes_and_fits_the_limit(mode):
    executor=PythonExecutor(safety_mode=mode,max_output_chars=300,output_limit='preview')
    code='print("HEAD" + "-" * 1000 + "TAIL")'
    for preview in (await executor.execute_async(code),executor(code)):
        assert len(preview)<=300
        assert preview.startswith('[Output preview: the output is 1009 characters, over the 300-character limit.')
        assert 'HEAD' in preview and 'TAIL' in preview
        left_out=int(preview.split('[... ')[1].split(' characters left out')[0])
        shown=preview.split(']\n',1)[1].split('\n[... ')[0]+preview.rsplit('...]\n',1)[1]
        assert left_out+len(shown)==1009
    # Too small for any preview: the error, not a cut.
    with pytest.raises(ToolOutputLimitError):
        await PythonExecutor(safety_mode=mode,max_output_chars=40,output_limit='preview').execute_async(code)


def test_python_output_limit_mode_is_validated():
    with pytest.raises(ValueError):
        PythonExecutor(output_limit='truncate')


@pytest.mark.asyncio
async def test_a_tool_output_limit_error_is_a_flagged_tool_result():
    from magic_llm.agent.tool_executor import ToolExecutor
    from magic_llm.agent.types import CanonicalToolCall
    tools=ToolExecutor()
    tools.register('execute_python',PythonExecutor(max_output_chars=50).execute_async)
    result=await tools.execute_async(CanonicalToolCall('c','execute_python',{'code':'print("x" * 1000)'}))
    assert result.is_error and result.error_type=='ToolOutputLimitError'
    assert (result.output_limit_exceeded,result.output_chars,result.output_limit_chars)==(True,1001,50)
    assert json.loads(result.content)['limit_chars']==50


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != 'posix',reason='Owned process groups are POSIX-specific')
@pytest.mark.parametrize('parent_waits',[False,True])
@pytest.mark.parametrize('cancel',[False,True])
async def test_async_python_closes_descendant_pipes_even_after_parent_exit(tmp_path,parent_waits,cancel):
    marker=tmp_path/'descendant-started'
    descendant=f'from pathlib import Path; import time; Path({str(marker)!r}).write_text("ready"); time.sleep(10)'
    code=f'import subprocess,sys,time\nsubprocess.Popen([sys.executable,"-c",{descendant!r}])\n'
    if parent_waits:code+='time.sleep(10)'
    executor=PythonExecutor(timeout=10 if cancel else .2)
    task=asyncio.create_task(executor.execute_async(code))
    for _ in range(100):
        if marker.exists():break
        await asyncio.sleep(.005)
    else:
        task.cancel()
        await asyncio.gather(task,return_exceptions=True)
        pytest.fail('descendant did not start')
    if cancel:task.cancel()
    started=time.monotonic()
    with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
        await asyncio.wait_for(task,2)
    assert time.monotonic()-started < 1, 'cleanup must finish before the outer test timeout'
