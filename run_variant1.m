% Вариант 1. Запустить целиком (Run). Дополнительные toolbox не нужны.
clearvars; close all; clc
N = 64; fs = 20e6; cpList = [4 8 16 32];
sn = 0:4:20; eb = 0:2:10; limit = 1e-3;
S = 10000; seed = 42; rng(seed,'twister');
bins = mod([-26:-1 1:26],N)+1;
K = 2*numel(bins); M = S*K;
out = fullfile(fileparts(mfilename('fullpath')),'results');
if ~exist(out,'dir'), mkdir(out); end
diary(fullfile(out,'run.txt')); diary on
fprintf('MATLAB %s, %s. Seed %d, bits per point %d\n',version,computer,seed,M);

%% Передатчик. Первый столбец нужен для истории канала.
bits = rand(K,S+1)>=0.5;
X = ((1-2*bits(1:2:end,:))+1i*(1-2*bits(2:2:end,:)))/sqrt(2);
gridX = zeros(N,S+1); gridX(bins,:) = X;
x = sqrt(N)*ifft(gridX,N,1);
% Бокс — Мюллер: E|W|^2 = 1. Общий шум на полезных отсчетах.
radius = sqrt(-log(1-rand(N,S)));
W = radius.*exp(2i*pi*rand(N,S));
ref = X(:,2:end); truth = bits(:,2:end);
T = (N+cpList)/fs; R = K./T/1e6;

%% Базовая модель A и проверка QPSK
[y,H] = linkSignal(x,16,1,bins);
[z,e] = receive(y,H,bins,truth);
assert(e==0 && norm(z-ref,'fro')<1e-10);
nBase = sweep(y,H,bins,truth,W,10.^(-eb/20)/sqrt(2));
theory = 0.5*erfc(sqrt(10.^(eb/10)));
writetable(table(eb',nBase',nBase'/M,theory','VariableNames', ...
    {'EbN0_dB','errors','BER','theory'}),fullfile(out,'base.csv'));
drawCurves(eb,[theory;nBase/M],{'QPSK theory','A simulation'}, ...
    'E_b/N_0 (dB)',M,fullfile(out,'base.png'));
sigma = 10.^(-sn/20);
control = sweep(y,H,bins,truth,W,sigma);
writetable(table(sn',control',control'/M,'VariableNames', ...
    {'EsN0_dB','errors','BER'}),fullfile(out,'A.csv'));
fprintf('A: noiseless BER = 0\n');

%% Многолучевые каналы. Каждая строка соответствует одной длине CP.
delays = {[0 3 8],[0 8 24]}; names = 'BC';
a = [1 .5 .25]; a = a/norm(a);
labels = [{'A'},arrayfun(@(p) sprintf('CP = %d',p),cpList,'UniformOutput',false)];
for c = 1:2
    ch = names(c); d = delays{c};
    h = zeros(max(d)+1,1); h(d+1) = a;
    counts = zeros(numel(cpList),numel(sn));
    clean = zeros(numel(cpList),1); evm = clean;
    for j = 1:numel(cpList)
        p = cpList(j);
        [y,H] = linkSignal(x,p,h,bins);
        [z,clean(j)] = receive(y,H,bins,truth);
        evm(j) = 100*norm(z-ref,'fro')/norm(ref,'fro');
        if p>=max(d), assert(clean(j)==0 && evm(j)<1e-10); end
        counts(j,:) = sweep(y,H,bins,truth,W,sigma);
    end
    ber = counts/M;
    good = find(ber(:,end)<=limit);
    selected = false(numel(cpList),1);
    if isempty(good)
        fprintf('%s: no feasible CP at %g dB\n',ch,sn(end));
    else
        [~,ii] = max(R(good)); selected(good(ii)) = true;
        fprintf('%s: selected CP = %d\n',ch,cpList(selected));
    end
    result = table(cpList',1e6*T',R',clean,evm,counts(:,end),ber(:,end),selected, ...
        'VariableNames',{'CP','T_us','R_Mbps','clean_errors','EVM_pct','errors20','BER20','selected'});
    disp(result); writetable(result,fullfile(out,[ch '_summary.csv']));
    cols = arrayfun(@(v) sprintf('BER_%d',v),sn,'UniformOutput',false);
    writetable(array2table([cpList' ber],'VariableNames',[{'CP'} cols]), ...
        fullfile(out,[ch '_BER.csv']));
    fprintf('%s: theoretical BER for sufficient CP at 20 dB = %.8g\n', ...
        ch,mean(0.5*erfc(abs(H)/sqrt(2)/sigma(end))));
    drawCurves(sn,[control/M;ber],labels,'E_s/N_0 (dB)',M,fullfile(out,[ch '.png']));
end
diary off

function [y,H] = linkSignal(x,p,h,bins)
    N = size(x,1);
    tx = [x(end-p+1:end,:);x];
    stream = filter(h,1,tx(:)); % непрерывная линейная свертка
    blocks = reshape(stream,N+p,[]);
    y = blocks(p+1:end,2:end);
    H = fft(h(:),N); H = H(bins); H = H(:);
    assert(all(abs(H)>1e-12));
end

function [z,e] = receive(y,H,bins,bits)
    N = size(y,1); Y = fft(y,N,1)/sqrt(N);
    z = Y(bins,:)./H;
    e = nnz((real(z)<0)~=bits(1:2:end,:)) + nnz((imag(z)<0)~=bits(2:2:end,:));
end

function counts = sweep(y,H,bins,bits,W,sigma)
    counts = zeros(size(sigma));
    for i = 1:numel(sigma)
        [~,counts(i)] = receive(y+sigma(i)*W,H,bins,bits);
    end
end

function drawCurves(u,v,labels,xtext,M,path)
    f = figure('Color','w','Position',[100 100 850 450]);
    ax = axes('Parent',f,'YScale','log'); hold(ax,'on'); grid(ax,'on');
    styles = {'--s','-o','-d','--s',':+'}; sizes = [5 5 11 8 6];
    for i = 1:size(v,1)
        row = v(i,:); zero = row==0; row(zero) = NaN;
        lineObj = plot(ax,u,row,styles{i},'MarkerSize',sizes(i), ...
            'LineWidth',1.4,'DisplayName',labels{i});
        if any(zero)
            plot(ax,u(zero),ones(1,nnz(zero))*.5/M,'v','Color',lineObj.Color, ...
                'HandleVisibility','off');
        end
    end
    if size(v,1)>2
        plot(ax,u,1e-3*ones(size(u)),':k','HandleVisibility','off');
    end
    xlabel(ax,xtext); ylabel(ax,'BER'); xticks(ax,u); ylim(ax,[.2/M .5]);
    legend(ax,'Location','eastoutside');
    title(ax,'Downward triangles indicate zero observed errors');
    print(f,path,'-dpng','-r160');
end
