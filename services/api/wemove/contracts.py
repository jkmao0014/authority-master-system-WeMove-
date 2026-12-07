from __future__ import annotations
import math
from typing import Literal, Any
from pydantic import BaseModel, ConfigDict, Field, model_validator
class StrictModel(BaseModel):
    model_config=ConfigDict(extra='forbid')
class PoseSE3(StrictModel):
    frame_id: str
    child_frame_id: str
    position_m: tuple[float,float,float]
    quaternion_xyzw: tuple[float,float,float,float]
    covariance_6x6: list[float] | None=None
    @model_validator(mode='after')
    def check(self):
        if not all(math.isfinite(x) for x in (*self.position_m,*self.quaternion_xyzw)): raise ValueError('位姿不能含 NaN 或 Infinity')
        if abs(math.sqrt(sum(x*x for x in self.quaternion_xyzw))-1)>1e-6: raise ValueError('四元数必须归一化')
        if self.covariance_6x6 is not None and (len(self.covariance_6x6)!=36 or not all(math.isfinite(x) for x in self.covariance_6x6)): raise ValueError('协方差必须为 36 个有限值')
        return self
class CodeInput(StrictModel):
    scheme: Literal['numeric_v1','legacy_general','legacy_basic6']='numeric_v1'
    value: str = Field(min_length=1,max_length=904)
    representation: Literal['decimal','binary','chars']='decimal'
    rule_pack_id: str|None=None
    body_kind: Literal['full','three_quarter','half']|None=None
    profile_id: str|None=None
class ProjectInput(StrictModel):
    name: str=Field(min_length=1,max_length=120)
    description: str=Field(default='',max_length=2000)
class JobInput(StrictModel):
    job_type: Literal['geometry.generate','texture.generate','model.texture_apply','assembly.plan','simulation.validate','perception.detect','pose.estimate','grasp.plan','benchmark.run','workflow.demo','robot.dry_run','report.export','structure.import','structure.export','marble.simulate','assembly.ai_plan']
    project_id: str
    algorithm_version_id: str='mock@1.0'
    seed: int=Field(default=42,ge=0,le=2**32-1)
    inputs: dict[str,Any]=Field(default_factory=dict)
    parameters: dict[str,Any]=Field(default_factory=dict)
class ArtifactRef(StrictModel):
    artifact_id: str
    media_type: str
    sha256: str
    size_bytes: int=Field(ge=0)
    schema_version: str|None=None
class AlgorithmResult(StrictModel):
    status: Literal['succeeded','failed','canceled']='succeeded'
    execution_mode: Literal['mock','simulation','real']='mock'
    outputs: dict[str,Any]=Field(default_factory=dict)
    artifacts: list[dict[str,Any]]=Field(default_factory=list)
    metrics: dict[str,float|int|str]=Field(default_factory=dict)
    warnings: list[str]=Field(default_factory=list)
class VersionPatch(StrictModel):
    expected_version: int
    data: dict[str,Any]
class ExecutionInput(StrictModel):
    project_id: str
    plan_id: str
    mode: Literal['mock','simulation','real']='mock'
    calibration_id: str='demo-calibration@1'
    snapshot_id: str
    selected_grasp_id: str='demo-grasp@1'
    fail_step: int|None=Field(default=None,ge=0)
