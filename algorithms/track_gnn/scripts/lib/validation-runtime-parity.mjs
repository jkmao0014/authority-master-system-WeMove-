// P54-S: the ONLY permitted changes from the frozen TRAIN reference.
import {digest} from './physical-pilot-files.mjs';
export const METADATA_REPLACEMENTS=Object.freeze([
    ['HORIZON_RUNTIME_VERSION','VALIDATION_RUNTIME_VERSION'],
    ['horizon120-development-rapier-p53b-v1','horizon120-independent-validation-rapier-p54s-v1'],
    ['horizonExecutionError','validationExecutionError'],
    ['runHorizonDiagnosticTrial','runHorizonValidationTrial'],
    ['validateHorizonDiagnosticRecord','validateHorizonValidationRecord'],
    ["reservedRole === 'train-new'","reservedRole === 'validation-new'"],
    ["'P53B-runtime-'","'P54S-validation-runtime-'"]
].map(Object.freeze));
export function expectedValidationSource(reference){
    let result=reference.replaceAll('\r\n','\n').trimEnd();
    for(const[a,b]of METADATA_REPLACEMENTS){if(!result.includes(a))throw Error('P54S-missing-reference-metadata:'+a);result=result.split(a).join(b);}
    return result+'\n';
}
export function verifySourceParity(reference,validation){
    const expected=expectedValidationSource(reference),actual=validation.replaceAll('\r\n','\n').trimEnd()+'\n';
    if(actual!==expected)throw Error('P54S-physical-source-parity-mismatch: changes outside metadata whitelist');
    return{exactSourceParityAfterMetadataMapping:true,metadataReplacements:METADATA_REPLACEMENTS,
        referenceNormalizedSHA256:digest(reference.replaceAll('\r\n','\n').trimEnd()+'\n'),validationNormalizedSHA256:digest(actual),
        physicalEquationOrStopPolicyChanges:0,realEngineNumericalParityTested:false};
}
