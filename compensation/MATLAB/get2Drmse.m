function [rmse]=get2Drmse(UV,XY)

        idx = knnsearch(UV, XY);
        distances1 = sqrt(sum((XY - UV(idx, :)).^2, 2));
        rmse = sqrt(mean(distances1.^2));

end