function [XYZ1,F1,XYZ2,F2]=Sensor2ContactPts(AA,TOP_CP,TOP_TTP,BOT_CP,BOT_TTP)
[XYZ1,XYZ2,F1,F2]=Process_DSIF_FILE(AA);
AMPL=readtable(TOP_CP, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);
TOP_XYZ=[AMPLA(:,1:3)];
AMPL=readtable(TOP_TTP, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);
TOP_TIP=[AMPLA(:,1:3)];
AMPL=readtable(BOT_CP, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);
BOT_XYZ=[AMPLA(:,1:3)];
AMPL=readtable(BOT_TTP, 'VariableNamingRule', 'preserve');
AMPLA=table2array(AMPL);
BOT_TIP=[AMPLA(:,1:3)];

%%
[XYZ1,F1,XYZ2,F2]=mapTool2Contact(TOP_TIP,TOP_XYZ,BOT_TIP,BOT_XYZ,XYZ1,XYZ2,F1,F2);

[XYZ1,I]=unique(XYZ1,"rows");
[XYZ2,I2]=unique(XYZ2,"rows");
F1=F1(I,:);
F2=F2(I2,:);
end