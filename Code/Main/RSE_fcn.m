
function [RSE] = RSE_fcn(mat_true, mat_estimated)

    numerator = sum((mat_true - mat_estimated).^2, 'all');
    denominator = sum(mat_true.^2, 'all');
    RSE = numerator / denominator;

end