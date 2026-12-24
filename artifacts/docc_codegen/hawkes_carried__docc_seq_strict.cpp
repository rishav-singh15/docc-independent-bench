// hawkes_carried / docc_seq_strict: incorrect
// output 0: got -757.62571649015456, expected 235.42922038618076 (1/1 entries off)

#include "hawkes_carried_sdfg.h"

extern "C" void hawkes_carried_sdfg(double *t, int64_t n, double T, double mu, double alpha, double beta, int64_t _s0, double *_docc_ret_0)
{
    double _tmp_10;
    double tmp_12;
    double _tmp_8;
    double _tmp_7;
    bool tmp_0;
    double comp;
    double ll;
    double A;
    double tmp_6;
    int64_t i;
    double tmp_3;
    double _tmp_5;
    double _tmp_3;
    double tmp_1;
    double _tmp_11;
    double tmp_7;
    double tmp_4;
    double _tmp_1;
    double tmp_5;
    double _tmp_4;
    double tmp_9;
    double tmp_10;
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        A = _out;
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        ll = _out;
    }
    {
        double _in = 0.0;
        double _out;

        _out = _in;

        comp = _out;
    }
    for(i = 0;i < n;i = 1 + i)
    {
        if(0 < i)
        {
            {
                tmp_0 = 1;
            }
        }
        else if(i <= 0)
        {
            {
                tmp_0 = 0;
            }
        }
        if((0 != tmp_0))
        {
            {
                double _in = beta;
                double _out;

                _out = -_in;

                tmp_1 = _out;
            }
            {
                double _in1 = (reinterpret_cast<double *>(t))[i];
                double _in2 = 0.0;
                double _out;

                _out = _in1 - _in2;

                tmp_3 = _out;
            }
            {
                double _in1 = tmp_1;
                double _in2 = tmp_3;
                double _out;

                _out = _in1 * _in2;

                tmp_4 = _out;
            }
            {
                double _in1 = tmp_4;
                double _out;

                {
                    _out = exp(_in1);
                }

                _tmp_1 = _out;
            }
            {
                double _in1 = 1.0;
                double _in2 = A;
                double _out;

                _out = _in1 + _in2;

                tmp_5 = _out;
            }
            {
                double _in1 = _tmp_1;
                double _in2 = tmp_5;
                double _out;

                _out = _in1 * _in2;

                A = _out;
            }
        }
        {
            double _in1 = alpha;
            double _in2 = beta;
            double _out;

            _out = _in1 * _in2;

            tmp_6 = _out;
        }
        {
            double _in1 = tmp_6;
            double _in2 = A;
            double _out;

            _out = _in1 * _in2;

            _tmp_3 = _out;
        }
        {
            double _in1 = mu;
            double _in2 = _tmp_3;
            double _out;

            _out = _in1 + _in2;

            _tmp_4 = _out;
        }
        {
            double _in1 = _tmp_4;
            double _out;

            {
                _out = log(_in1);
            }

            _tmp_5 = _out;
        }
        {
            double _in1 = ll;
            double _in2 = _tmp_5;
            double _out;

            _out = _in1 + _in2;

            ll = _out;
        }
        {
            double _in = beta;
            double _out;

            _out = -_in;

            tmp_7 = _out;
        }
        {
            double _in1 = T;
            double _in2 = (reinterpret_cast<double *>(t))[i];
            double _out;

            _out = _in1 - _in2;

            tmp_9 = _out;
        }
        {
            double _in1 = tmp_7;
            double _in2 = tmp_9;
            double _out;

            _out = _in1 * _in2;

            tmp_10 = _out;
        }
        {
            double _in1 = tmp_10;
            double _out;

            {
                _out = exp(_in1);
            }

            _tmp_7 = _out;
        }
        {
            double _in1 = 1.0;
            double _in2 = _tmp_7;
            double _out;

            _out = _in1 - _in2;

            _tmp_8 = _out;
        }
        {
            double _in1 = 0.0;
            double _in2 = _tmp_8;
            double _out;

            _out = _in1 + _in2;

            comp = _out;
        }
    }
    {
        double _in1 = mu;
        double _in2 = T;
        double _out;

        _out = _in1 * _in2;

        tmp_12 = _out;
    }
    {
        double _in1 = ll;
        double _in2 = tmp_12;
        double _out;

        _out = _in1 - _in2;

        _tmp_10 = _out;
    }
    {
        double _in1 = alpha;
        double _in2 = comp;
        double _out;

        _out = _in1 * _in2;

        _tmp_11 = _out;
    }
    {
        double _in1 = _tmp_10;
        double _in2 = _tmp_11;
        double _out;

        _out = _in1 - _in2;

        (reinterpret_cast<double *>(_docc_ret_0))[0] = _out;
    }
    return ;

}
