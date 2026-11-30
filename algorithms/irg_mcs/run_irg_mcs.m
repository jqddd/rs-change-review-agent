function run_irg_mcs(input_path, output_path)
% Inference-only bridge for the locked Apache-2.0 IRG-McS demo.
% The preprocessing, feature/graph functions and MRF solver are unmodified.
s = load(input_path);
addpath(genpath(char(s.vendor_dir)));
addpath(char(s.graphcut_dir));
cd(fileparts(char(s.graphcut_dir))); % original MRF adds relative 'GC'
set(0, 'DefaultFigureVisible', 'off');
rng(double(s.rng_seed), 'twister');
assert(license('test','image_toolbox') && license('test','statistics_toolbox'), ...
    'IRG-McS requires Image Processing and Statistics toolboxes.');
% MATLAB's first exist() lookup can report 2 before its MEX cache refresh.
% Inspect the resolved extension; the actual native call will fail if unusable.
rehash path;
[~,~,mex_extension] = fileparts(which('graphCutMex'));
assert(strcmp(mex_extension,['.' mexext]), 'A working graphCutMex MEX is required.');
started = tic;
image_t1 = image_normlized(double(s.before), char(s.type_before));
image_t2 = image_normlized(double(s.after), char(s.type_after));
assert(all(isfinite(image_t1(:))) && all(isfinite(image_t2(:))), 'Degenerate normalization.');
[Cosup,~] = SLIC_Cosegmentation_v2(image_t1,image_t2,double(s.Ns),1);
CoNs = max(Cosup(:));
[t1_feature,t2_feature] = MSMfeature_extraction(Cosup,image_t1,image_t2);
Kmax = round(size(t1_feature,2)^0.5);
Kmin = round(Kmax/10);
assert(Kmin >= 2, 'Too few actual superpixels for original neighborhood means.');
Kmat = adaptiveKmat(t1_feature,t1_feature,t2_feature,t2_feature,Kmax,Kmin);
assert(all(Kmat>=2), 'Original adaptive K produced an empty-neighborhood case.');
labels = zeros(size(t1_feature,2),1);
CM_map_result = zeros(size(Cosup,1),size(Cosup,2),double(s.Niter));
for iter = 1:double(s.Niter)
    idex_unchange = labels==0;
    assert(nnz(idex_unchange)>=max(Kmat)+1, 'Too few unchanged graph-library nodes for the next iteration.');
    t1_feature_lib = t1_feature(:,idex_unchange);
    t2_feature_lib = t2_feature(:,idex_unchange);
    [fx,fy] = CalculateChangeLevel(t1_feature_lib,t1_feature,t2_feature_lib,t2_feature,Kmat);
    fx_result(:,iter) = remove_outlier(fx);
    fy_result(:,iter) = remove_outlier(fy);
    assert(all(isfinite(fx_result(:,iter))) && all(isfinite(fy_result(:,iter))) ...
        && max(fx_result(:,iter))>0 && max(fy_result(:,iter))>0, ...
        'Degenerate graph differences; original MRF normalization is undefined.');
    [CM_map,labels] = MRF_CoSegmentation(Cosup,double(s.lambda),t1_feature,t2_feature,fx_result(:,iter),fy_result(:,iter));
    assert(all(isfinite(CM_map(:))) && all(ismember(CM_map(:),[0,1])), 'Invalid native MRF labels.');
    CM_map_result(:,:,iter) = CM_map;
end
[difference_forward] = suplabel2DI(Cosup,fx_result(:,end));
[difference_backward] = suplabel2DI(Cosup,fy_result(:,end));
difference_fused = difference_forward/mean(difference_forward(:)) + difference_backward/mean(difference_backward(:));
mask = CM_map_result(:,:,end);
native_metadata = struct('matlab_version',version,'superpixels_actual',CoNs, ...
    'Ns_requested',double(s.Ns),'iterations',double(s.Niter),'lambda',double(s.lambda), ...
    'graphcut_mex',which('graphCutMex'),'Kmin',Kmin,'Kmax',Kmax, ...
    'elapsed_seconds',toc(started),'native_original_functions',true);
save(output_path,'mask','difference_forward','difference_backward','difference_fused', ...
    'CM_map_result','native_metadata','-v7');
end
