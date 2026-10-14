function [indx]=Remove_Outliers(XYZ1)
    
%% Compute Closest Point
ll=length(XYZ1(:,1));
indx=[1:ll]';
threshold=2;                %considered an outlier if min dist greater than this


%%
for i=1:ll


        Rcor=XYZ1(i,:)-XYZ1;
        Rval=sqrt(sum(Rcor.^2,2));
        Rval=sort(Rval);
        Rval=Rval(2:end,:);

        if min(Rval)>threshold
            indx(i)=nan;
        end

end

indx(any(isnan(indx), 2), :) = [];

end